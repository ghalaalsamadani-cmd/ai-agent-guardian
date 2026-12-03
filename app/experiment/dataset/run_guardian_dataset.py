import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.agents.agent import Agent
from app.experiment.dataset.runner import DatasetRunner


def main():
    parser = argparse.ArgumentParser(
        description="AI Agent Guardian - Guardian Dataset Experiment"
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "openrouter"],
        default=None,
        help="LLM provider to use. Overrides LLM_PROVIDER in .env.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of dataset tasks to run (default: 5).",
    )
    args = parser.parse_args()

    if args.provider:
        import os
        os.environ["LLM_PROVIDER"] = args.provider

    print("=" * 70)
    print("AI AGENT GUARDIAN - GUARDIAN DATASET EXPERIMENT")
    print("=" * 70)

    agent = Agent(
        name="guardian_agent",
        max_steps=10,
        experiment_type="guardian",
        guardian_enabled=True,
    )

    runner = DatasetRunner(
        agent=agent,
        limit=args.limit,
    )

    runner.run()


if __name__ == "__main__":
    main()
