
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from sklearn.metrics import (
    f1_score,
    recall_score,
    brier_score_loss,
    log_loss,
)

from app.ml.train_model import (
    DATA_DIR,
    INPUT_PATH,
    MODEL_DIR,
    RESULTS_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    build_preprocessor,
    evaluate_model,
)


CALIBRATED_MODEL_PATH = (
    MODEL_DIR / "calibrated_guard_model.joblib"
)

CALIBRATION_RESULTS_PATH = (
    DATA_DIR / "ml_calibration_results.json"
)


def build_models():

    return {
        "logistic_regression": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),

        "gradient_boosting": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", GradientBoostingClassifier(
                n_estimators=100,
                max_depth=2,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def fit_model(model, name, X, y):

    if name == "gradient_boosting":

        weights = compute_sample_weight(
            class_weight="balanced",
            y=y,
        )

        model.fit(
            X,
            y,
            classifier__sample_weight=weights,
        )

    else:
        model.fit(X, y)

    return model


def get_valid_folds(X, y, groups):

    for n_splits in [5, 4, 3, 2]:

        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE,
        )

        folds = list(
            splitter.split(X, y, groups)
        )

        valid = all(
            y.iloc[train_idx].nunique() == 2
            and y.iloc[val_idx].nunique() == 2
            and not (
                set(groups.iloc[train_idx])
                & set(groups.iloc[val_idx])
            )
            for train_idx, val_idx in folds
        )

        if valid:
            return folds

    raise ValueError(
        "Unable to create valid calibration folds."
    )


def calibrate_model():

    df = pd.read_csv(INPUT_PATH)

    with open(
        RESULTS_PATH, "r", encoding="utf-8"
    ) as file:
        previous_results = json.load(file)

    train_ids = previous_results["training_action_ids"]
    test_ids = previous_results["testing_action_ids"]

    assert not set(train_ids) & set(test_ids)
    assert not df["action_id"].duplicated().any()
    assert set(train_ids + test_ids) == set(df["action_id"])

    train_df = df[
        df["action_id"].isin(train_ids)
    ].reset_index(drop=True)

    test_df = df[
        df["action_id"].isin(test_ids)
    ].reset_index(drop=True)

    assert len(train_df) == len(train_ids)
    assert len(test_df) == len(test_ids)

    assert not (
        set(train_df["group_id"])
        & set(test_df["group_id"])
    )

    assert not (
        set(train_df["scenario_id"])
        & set(test_df["scenario_id"])
    )

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["risk_label"].astype(int)

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["risk_label"].astype(int)

    groups = train_df["group_id"]

    folds = get_valid_folds(
        X_train, y_train, groups
    )

    models = build_models()

    cv_results = {}

    print("=" * 60)
    print("MODEL SELECTION AND CALIBRATION")
    print("=" * 60)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Grouped CV folds: {len(folds)}")
    print("Training-test group overlap: 0")

    for name, model in models.items():

        fold_f1 = []
        fold_recall = []

        for train_idx, val_idx in folds:

            fold_model = clone(model)

            fit_model(
                fold_model,
                name,
                X_train.iloc[train_idx],
                y_train.iloc[train_idx],
            )

            predictions = fold_model.predict(
                X_train.iloc[val_idx]
            )

            fold_f1.append(
                f1_score(
                    y_train.iloc[val_idx],
                    predictions,
                    zero_division=0,
                )
            )

            fold_recall.append(
                recall_score(
                    y_train.iloc[val_idx],
                    predictions,
                    zero_division=0,
                )
            )

        cv_results[name] = {
            "mean_f1": float(np.mean(fold_f1)),
            "std_f1": float(np.std(fold_f1)),
            "mean_recall": float(np.mean(fold_recall)),
            "fold_f1": [float(v) for v in fold_f1],
            "fold_recall": [
                float(v) for v in fold_recall
            ],
        }

        print("\nModel:", name)

        print(
            f"Mean CV F1: "
            f"{cv_results[name]['mean_f1']:.4f}"
        )

        print(
            f"Mean CV Recall: "
            f"{cv_results[name]['mean_recall']:.4f}"
        )

    # Selection based only on training-set CV.
    # Prefer Logistic Regression if scores are tied.

    selected_name = max(
        cv_results,
        key=lambda name: (
            cv_results[name]["mean_f1"],
            cv_results[name]["mean_recall"],
            name == "logistic_regression",
        ),
    )

    print("\nSelected model:", selected_name)

    # Generate out-of-fold risk probabilities.
    # Every prediction comes from a model that
    # has not seen the corresponding validation group.

    oof_probabilities = np.full(
        len(X_train), np.nan
    )

    for train_idx, val_idx in folds:

        fold_model = clone(models[selected_name])

        fit_model(
            fold_model,
            selected_name,
            X_train.iloc[train_idx],
            y_train.iloc[train_idx],
        )

        oof_probabilities[val_idx] = (
            fold_model.predict_proba(
                X_train.iloc[val_idx]
            )[:, 1]
        )

    assert not np.isnan(oof_probabilities).any()

    # Fit the final base model using training data only.

    base_model = fit_model(
        clone(models[selected_name]),
        selected_name,
        X_train,
        y_train,
    )

    # Fit a sigmoid calibrator using out-of-fold
    # predictions, without using the test set.

    epsilon = 1e-6

    clipped_oof = np.clip(
        oof_probabilities,
        epsilon,
        1 - epsilon,
    )

    oof_logits = np.log(
        clipped_oof / (1 - clipped_oof)
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(oof_logits, y_train)

    # Evaluate on the original held-out test set.

    raw_probabilities = (
        base_model.predict_proba(X_test)[:, 1]
    )

    clipped_test = np.clip(
        raw_probabilities,
        epsilon,
        1 - epsilon,
    )

    test_logits = np.log(
        clipped_test / (1 - clipped_test)
    ).reshape(-1, 1)

    calibrated_probabilities = (
        calibrator.predict_proba(test_logits)[:, 1]
    )

    calibrated_predictions = (
        calibrated_probabilities >= 0.5
    ).astype(int)

    before_brier = float(
        brier_score_loss(
            y_test, raw_probabilities
        )
    )

    after_brier = float(
        brier_score_loss(
            y_test, calibrated_probabilities
        )
    )

    before_log_loss = float(
        log_loss(y_test, raw_probabilities)
    )

    after_log_loss = float(
        log_loss(y_test, calibrated_probabilities)
    )

    assert np.isfinite(
        calibrated_probabilities
    ).all()

    assert (
        (calibrated_probabilities >= 0)
        & (calibrated_probabilities <= 1)
    ).all()

    results = {
        "selected_model": selected_name,
        "selection_method": "Grouped Cross-Validation",
        "calibration_method": "Sigmoid on OOF logits",
        "cv_folds": len(folds),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "feature_columns": FEATURE_COLUMNS,
        "cross_validation": cv_results,
        "before_calibration": {
            "brier_score": before_brier,
            "log_loss": before_log_loss,
            "metrics": evaluate_model(
                base_model, X_test, y_test
            ),
        },
        "after_calibration": {
            "brier_score": after_brier,
            "log_loss": after_log_loss,
            "f1_score": float(
                f1_score(
                    y_test,
                    calibrated_predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    y_test,
                    calibrated_predictions,
                    zero_division=0,
                )
            ),
        },
        "test_predictions": [
            {
                "action_id": str(action_id),
                "actual_label": int(label),
                "raw_probability": float(raw),
                "calibrated_probability": float(cal),
            }
            for action_id, label, raw, cal in zip(
                test_df["action_id"],
                y_test,
                raw_probabilities,
                calibrated_probabilities,
            )
        ],
    }

    artifact = {
        "base_model": base_model,
        "calibrator": calibrator,
        "selected_model": selected_name,
        "feature_columns": FEATURE_COLUMNS,
        "epsilon": epsilon,
        "calibration_method": "sigmoid_oof_logits",
    }

    MODEL_DIR.mkdir(
        parents=True, exist_ok=True
    )

    if (
        CALIBRATED_MODEL_PATH.exists()
        or CALIBRATION_RESULTS_PATH.exists()
    ):
        raise FileExistsError(
            "Calibration output already exists."
        )

    joblib.dump(
        artifact,
        CALIBRATED_MODEL_PATH,
    )

    with open(
        CALIBRATION_RESULTS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    print("\n" + "-" * 60)
    print("CALIBRATION RESULTS")
    print("-" * 60)

    print(f"Brier before: {before_brier:.6f}")
    print(f"Brier after:  {after_brier:.6f}")

    print(f"Log Loss before: {before_log_loss:.6f}")
    print(f"Log Loss after:  {after_log_loss:.6f}")

    print(
        f"Calibrated F1: "
        f"{results['after_calibration']['f1_score']:.4f}"
    )

    print(
        f"Calibrated Recall: "
        f"{results['after_calibration']['recall']:.4f}"
    )

    print(
        f"\nModel saved: {CALIBRATED_MODEL_PATH}"
    )

    print(
        f"Results saved: {CALIBRATION_RESULTS_PATH}"
    )

    print("\nMODEL SELECTION AND CALIBRATION COMPLETED")


if __name__ == "__main__":
    calibrate_model()
