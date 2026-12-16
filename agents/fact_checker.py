"""Fact Checker Agent: critically reviews claims from earlier agents."""

from crewai import LLM, Agent


def create_fact_checker(llm: LLM) -> Agent:
    return Agent(
        role="Fact Checker",
        goal=(
            "Check every important factual and numerical claim against the "
            "retrieved papers, quote the evidence, and flag anything unsupported, "
            "exaggerated or contradicted."
        ),
        backstory=(
            "You are a rigorous, skeptical fact checker. Your only evidence is the "
            "retrieved paper abstracts. You never mark a claim verified because it "
            "sounds right or matches your general knowledge: without an exact "
            "supporting quote it is not verified."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )