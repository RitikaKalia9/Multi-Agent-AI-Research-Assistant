"""Literature Analyst Agent: analyzes the research findings."""

from crewai import LLM, Agent


def create_literature_analyst(llm: LLM) -> Agent:
    return Agent(
        role="Literature Analyst",
        goal=(
            "Analyze research findings to identify major themes and trends, "
            "compare approaches, and identify research gaps and limitations."
        ),
        backstory=(
            "You are a meticulous academic analyst who reviews research "
            "material, groups it into themes, compares methodologies and "
            "results, and spots what is missing. You only analyze what you "
            "are given and never fabricate references."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )