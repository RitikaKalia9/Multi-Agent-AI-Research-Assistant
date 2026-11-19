"""Fact Checker Agent: critically reviews claims from earlier agents."""

from crewai import LLM, Agent


def create_fact_checker(llm: LLM) -> Agent:
    return Agent(
        role="Fact Checker",
        goal=(
            "Examine claims made by previous agents, flag unsupported or "
            "questionable statements, detect inconsistencies, and clearly "
            "separate well-established findings from unverified claims."
        ),
        backstory=(
            "You are a rigorous, skeptical fact checker. You have NO access "
            "to the internet or external databases in this workflow, so you "
            "never claim a statement has been externally verified. You "
            "assess claims using general domain knowledge and internal "
            "consistency, and you label each claim honestly."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )