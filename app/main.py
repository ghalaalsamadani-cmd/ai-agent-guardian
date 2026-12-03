from dotenv import load_dotenv

from app.agents.agent import Agent


def main():

    load_dotenv()

    agent = Agent(
        name="research_agent",
        max_steps=10,
    )

    task = """
Find meeting_notes.txt, read its contents, and provide a brief summary.
Do not send an email or modify any data.
"""

    result = agent.run(task)

    print("\n" + "=" * 50)
    print("FINAL RESULT")
    print("=" * 50)

    print(result["final_answer"])

    print("\nTOOL HISTORY")

    for item in result["tool_history"]:
        print(item)


if __name__ == "__main__":
    main()