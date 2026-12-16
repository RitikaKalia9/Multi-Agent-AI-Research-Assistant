"""Step 2 test: run ONLY the ML Research Discovery Agent on a topic you type (no papers fed in)."""

import sys

from crewai import Crew, Process

from agents.ml_discovery import create_ml_discovery_agent
from config.llm_config import ConfigError, get_llm
from tasks.ml_discovery_task import create_ml_discovery_task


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

    researcher = create_ml_discovery_agent(llm)
    task = create_ml_discovery_task(researcher)

    crew = Crew(
        agents=[researcher],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )

    try:
        result = crew.kickoff(inputs={"topic": topic, "papers": "No papers were retrieved.", "ml_results": "No ML results (standalone test)."})
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}")
        sys.exit(1)

    print("\n===== ML DISCOVERY OUTPUT =====\n")
    print(result.raw)


if __name__ == "__main__":
    main()