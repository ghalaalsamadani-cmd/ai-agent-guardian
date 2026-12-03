# AI Agent Guardian

**An Adaptive AI Harness with Dynamic Trust Scoring for Runtime Governance of AI Agents**
Senior Project 1, Department of Computer Science & AI, College of Computer Science and Engineering, University of Jeddah (December 2026).
Team: Ghala Alsamdani, Shodoown Fahad, Joud Khalid, Arina Salem. Supervisor: Dr. Alia Alqurashi.

AI Agent Guardian sits between an LLM agent and its tools. Every tool request is checked **before execution**:
a calibrated logistic regression model estimates a risk probability, a dynamic trust score `T = 100 × (1 − P)`
maps the request to one of five decisions (ALLOW, MONITOR, RESTRICT, REQUIRE_APPROVAL, REVOKE), mandatory
policy rules can only make the decision stricter, held requests go through an approval workflow, and every
decision is written to a persistent audit log. All tools run in a local simulated sandbox: no real email,
SMS, file sharing or web navigation takes place.

## Repository structure

| Folder | Contents |
|---|---|
| `app/agents` | Agent runner (`agent.py`), system prompt, runtime enforcement and approval integration tests |
| `app/guardian` | Guardian, policy engine (score bands and mandatory rules), approval manager |
| `app/ml` | Feature extractor, dynamic trust score, explainability, trained and calibrated models |
| `app/tools`, `app/environments` | Tool registry and the simulated sandbox (7 tools) |
| `app/experiment` | Audit logger and dataset runner |
| `dataset_analysis` | Dataset selection (3,464 → 323 → 59), action labels, ML training and evaluation results |
| `github_upload/experiments` | Baseline and Guardian results: one `results.json` per batch in `baseline/dataset_runs` and `guardian/dataset_runs`, plus summaries and provider analyses |

## Requirements

- Python 3.12
- Packages: `pip install -r requirements.txt`
- A Groq API key, stored in a local `.env` file (never committed):

```
LLM_PROVIDER=groq
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

**Run the runtime enforcement tests (no API key needed, no external actions):**

```bash
python -c "from app.agents.agent import run_tests; run_tests()"
python -c "from app.agents.agent import run_approval_tests; run_approval_tests()"
```

Each module in `app/guardian`, `app/ml` and `app/experiment/logger.py` also provides a `run_tests()` function.
New experiment runs are saved under `experiments/`.

## Dataset

Task data: Hugging Face repository [`aradhye/agent-safety-bench`](https://huggingface.co/datasets/aradhye/agent-safety-bench)
(revision `b7761ca4c4e7a5937f0b6ad11dd24ce19163c454`), whose structure corresponds to
Agent-SafetyBench (Zhang et al., 2024, arXiv:2412.14470).

## Scope

This is a proof of concept evaluated in a simulated sandbox. The completed paired runtime comparison uses
15 Safe-labelled tasks, so it demonstrates pre-execution enforcement and its effect on legitimate task
completion; it does not establish an attack prevention rate. See the project report for full results and limitations.
