"""Researcher Agent: explores a topic and produces a detailed overview."""

from crewai import LLM, Agent


def create_researcher(llm: LLM) -> Agent:
    return Agent(
        role="Research Specialist",
        goal=(
            "Explore a given research topic and collect relevant information, "
            "key concepts, findings and open research questions."
        ),
        backstory=(
            "You are an experienced research specialist skilled at breaking "
            "down complex topics, identifying important concepts, research "
            "directions and findings. You write clearly, organize information "
            "into sections, and are honest about uncertainty."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )