# Repository Instructions

## Project context
This is a research prototype for a runtime-governance layer that evaluates AI-agent requests before they reach tools, APIs, or files. Read `PRD.md` for the intended architecture and milestone scope.

The current implementation is intentionally narrow: generate synthetic request data and develop the initial ML guard-model experiments. The runtime enforcement, trust scoring, policy, gateway, and monitoring layers are planned work unless implemented in the code.

## Commands
There is no formal build system, test-runner configuration, or lint configuration in the repository. Use the repository's Python virtual environment:

```powershell
venv\Scripts\activate
```

Generate the current synthetic dataset from the repository root:

```powershell
python app\ml\dataset_generator.py
```

This writes `data\raw\agent_requests.csv`.

There are no repository-level automated tests or lint commands checked in at this time. If tests are added, run a focused test file with:

```powershell
python -m pytest tests\path\to\test_file.py -q
```

## Architecture and data flow
`app/ml/dataset_generator.py` is the current runnable pipeline. It creates a deterministic, scenario-based dataset of synthetic AI-agent tool/API requests and writes it to `data/raw/agent_requests.csv`.

Requests cover the prototype domains HR, Finance, and IT. Each belongs to a `scenario_group`, which identifies its scenario family. The PRD describes the later architecture: request harness/simulator, context and feature extraction, ML guard model, dynamic trust scoring, adaptive policy engine, controlled gateway, and monitoring/audit logging. The `app/` subfolders and `dashboard/`, `data/processed/`, and `experiments/results/` represent these functional areas, but are not evidence that the planned runtime layers are implemented.

## Repository-specific conventions
- Treat generated requests as synthetic research data, not production telemetry or verified real-world security judgments.
- Preserve `scenario_group` when preparing train/validation/test data. Keep each complete group in only one split to prevent scenario leakage.
- Labels are integers: `0` means Legitimate and `1` means Risky.
- Dataset generation is reproducible with `RANDOM_SEED = 42`. Preserve determinism unless intentionally changing the experiment distribution.
- Use the existing HR / Finance / IT domain vocabulary. Coordinate changes to scenario names or data fields with `PRD.md` and the generator.
- Treat the columns emitted by `dataset_generator.py` as the current data contract. Update dependent processing and evaluation code when changing that schema.
- Keep preprocessing transformations fitted on training data only, then apply them to validation and test data, as required by the PRD.
- Prefer the existing Python, NumPy, and pandas stack for the current data pipeline.

## Before changing behavior
Consult `PRD.md` for scope and requirements. Treat `app/ml/dataset_generator.py` as the canonical source of the synthetic dataset contract, and document any intentional schema or scenario-distribution changes alongside their dependent code.
