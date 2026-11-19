"""Research Report Writer Agent: produces the final report."""

from crewai import LLM, Agent


def create_report_writer(llm: LLM) -> Agent:
    return Agent(
        role="Research Report Writer",
        goal=(
            "Combine the outputs of the other agents into a clear, "
            "well-structured research report that explicitly marks claims "
            "needing further verification."
        ),
        backstory=(
            "You are a professional academic writer who turns research "
            "notes, literature analysis and fact-check results into polished "
            "reports. You stay faithful to the source material, never add "
            "invented facts or citations, and always preserve the fact "
            "checker's warnings."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )