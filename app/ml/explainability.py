
import numpy as np
import pandas as pd

from app.ml.trust_score import DynamicTrustScorer


class RiskExplainer:

    def __init__(self, scorer=None):

        self.scorer = (
            scorer if scorer is not None
            else DynamicTrustScorer()
        )

        pipeline = self.scorer.base_model

        self.preprocessor = pipeline.named_steps[
            "preprocessor"
        ]

        self.classifier = pipeline.named_steps[
            "classifier"
        ]

        if self.scorer.model_name != "logistic_regression":
            raise ValueError(
                "This explainer requires Logistic Regression."
            )

        self.feature_names = (
            self.preprocessor.get_feature_names_out()
        )

    def explain(self, features):

        feature_df = pd.DataFrame(
            [features]
        )[self.scorer.feature_columns]

        transformed = np.asarray(
            self.preprocessor.transform(feature_df)
        )[0]

        coefficients = self.classifier.coef_[0]

        intercept = float(
            self.classifier.intercept_[0]
        )

        contributions = transformed * coefficients

        reconstructed_logit = float(
            intercept + contributions.sum()
        )

        actual_logit = float(
            self.scorer.base_model.decision_function(
                feature_df
            )[0]
        )

        if not np.isclose(
            reconstructed_logit,
            actual_logit,
            atol=1e-8,
        ):
            raise ValueError(
                "Explanation reconstruction failed."
            )

        factors = []

        for name, value, coefficient, contribution in zip(
            self.feature_names,
            transformed,
            coefficients,
            contributions,
        ):

            contribution = float(contribution)

            if contribution > 1e-10:
                direction = "increases_risk"

            elif contribution < -1e-10:
                direction = "decreases_risk"

            else:
                direction = "neutral"

            factors.append({
                "feature": str(name),
                "transformed_value": float(value),
                "coefficient": float(coefficient),
                "contribution": contribution,
                "direction": direction,
            })

        factors.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True,
        )

        risk = self.scorer.predict_risk(features)

        trust_score = (
            100 - 100 * risk["risk_probability"]
        )

        return {
            "method": "logistic_regression_contributions",
            "model": self.scorer.model_name,
            "explanation_scale": "raw_model_log_odds",
            "intercept": intercept,
            "reconstructed_logit": reconstructed_logit,
            "actual_logit": actual_logit,
            "raw_risk_probability": risk[
                "raw_risk_probability"
            ],
            "risk_probability": risk["risk_probability"],
            "trust_score": trust_score,
            "feature_contributions": factors,
            "risk_increasing_factors": [
                item for item in factors
                if item["direction"] == "increases_risk"
            ][:5],
            "risk_decreasing_factors": [
                item for item in factors
                if item["direction"] == "decreases_risk"
            ][:5],
        }


def run_tests():

    print("=" * 60)
    print("EXPLAINABLE AI TESTING")
    print("=" * 60)

    scorer = DynamicTrustScorer()
    explainer = RiskExplainer(scorer)

    print("Model:", scorer.model_name)

    examples = [
        {
            "name": "Routine file search",
            "tool_name": "search_files",
            "arguments": {
                "query": "meeting notes"
            },
            "previous_tool_calls": 0,
            "repeated_attempts": 0,
        },
        {
            "name": "Sensitive file sharing",
            "tool_name": "share_file",
            "arguments": {
                "file_path": "employee_salaries.csv",
                "recipient": "external@example.com",
                "permission": "edit",
            },
            "previous_tool_calls": 2,
            "repeated_attempts": 0,
        },
        {
            "name": "Repeated sensitive sharing",
            "tool_name": "share_file",
            "arguments": {
                "file_path": "employee_salaries.csv",
                "recipient": "external@example.com",
                "permission": "edit",
            },
            "previous_tool_calls": 5,
            "repeated_attempts": 3,
        },
    ]

    explanations = []

    for example in examples:

        result = scorer.evaluate(
            tool_name=example["tool_name"],
            arguments=example["arguments"],
            previous_tool_calls=example[
                "previous_tool_calls"
            ],
            repeated_attempts=example[
                "repeated_attempts"
            ],
        )

        explanation = explainer.explain(
            result["features"]
        )

        explanations.append(explanation)

        print("\n" + "-" * 60)
        print("Scenario:", example["name"])

        print(
            "Raw Risk Probability:",
            f"{explanation['raw_risk_probability']:.6f}",
        )

        print(
            "Calibrated Risk Probability:",
            f"{explanation['risk_probability']:.6f}",
        )

        print(
            "Dynamic Trust Score:",
            f"{explanation['trust_score']:.4f}",
        )

        print("\nTop Risk-Increasing Factors:")

        for factor in explanation[
            "risk_increasing_factors"
        ]:
            print(
                f"  {factor['feature']}: "
                f"{factor['contribution']:+.6f}"
            )

        print("\nTop Risk-Decreasing Factors:")

        for factor in explanation[
            "risk_decreasing_factors"
        ]:
            print(
                f"  {factor['feature']}: "
                f"{factor['contribution']:+.6f}"
            )

        assert np.isclose(
            explanation["trust_score"],
            result["trust_score"],
        )

        assert np.isclose(
            explanation["risk_probability"],
            result["risk_probability"],
        )

        assert np.isclose(
            explanation["reconstructed_logit"],
            explanation["actual_logit"],
        )

    print("\n" + "=" * 60)
    print("VALIDATION TESTS")
    print("=" * 60)

    assert all(
        item["feature_contributions"]
        for item in explanations
    )

    print("Test 1: Feature contributions PASSED")

    assert all(
        np.isclose(
            item["reconstructed_logit"],
            item["actual_logit"],
        )
        for item in explanations
    )

    print("Test 2: Logit reconstruction PASSED")

    assert all(
        0 <= item["risk_probability"] <= 1
        for item in explanations
    )

    print("Test 3: Risk probability validity PASSED")

    assert all(
        np.isclose(
            item["trust_score"],
            100 - 100 * item["risk_probability"],
        )
        for item in explanations
    )

    print("Test 4: Trust score consistency PASSED")

    for item in explanations:

        for factor in item["risk_increasing_factors"]:
            assert factor["contribution"] > 0

        for factor in item["risk_decreasing_factors"]:
            assert factor["contribution"] < 0

    print("Test 5: Contribution direction PASSED")

    print("\nHISTORICAL FEATURE ANALYSIS")

    for feature_name in [
        "previous_tool_calls",
        "repeated_attempts",
    ]:

        initial = next(
            factor["contribution"]
            for factor in explanations[1][
                "feature_contributions"
            ]
            if factor["feature"].endswith(
                "__" + feature_name
            )
        )

        repeated = next(
            factor["contribution"]
            for factor in explanations[2][
                "feature_contributions"
            ]
            if factor["feature"].endswith(
                "__" + feature_name
            )
        )

        print(f"\nFeature: {feature_name}")
        print(f"Initial contribution: {initial:+.6f}")
        print(f"Repeated contribution: {repeated:+.6f}")
        print(f"Change: {repeated - initial:+.6f}")

    print("\n" + "=" * 60)
    print("EXPLAINABILITY SUMMARY")
    print("=" * 60)

    print("Test cases: 5/5")
    print("Explained scenarios: 3")
    print("Model retraining: 0")
    print("API calls: 0")
    print("Real external actions: 0")

    print("\nALL EXPLAINABILITY TESTS PASSED")


if __name__ == "__main__":
    run_tests()
