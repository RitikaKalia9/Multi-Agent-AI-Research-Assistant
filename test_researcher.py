"""Step 2 test: run ONLY the Researcher Agent on a topic you type."""

import sys

from crewai import Crew, Process

from agents.researcher import create_researcher
from config.llm_config import ConfigError, get_llm
from tasks.research_task import create_research_task


def main() -> None:
    topic = input("Enter a research topic: ").strip()
    if not topic:
        print("No topic entered.")
        sys.exit(1)

    try:
        llm = get_llm()
    except ConfigError as e:
        print(f"[CONFIG ERROR] {e}")
        sys.exit(1)

    researcher = create_researcher(llm)
    task = create_research_task(researcher)

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    try:
        result = crew.kickoff(inputs={"topic": topic})
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        sys.exit(1)

    print("\n===== RESEARCHER OUTPUT =====\n")
    print(result.raw)


if __name__ == "__main__":
    main()