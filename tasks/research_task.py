"""Task for the Researcher Agent."""

from crewai import Agent, Task


def create_research_task(agent: Agent) -> Task:
    return Task(
        description=(
            "Research the topic: {topic}\n\n"
            "Produce a detailed research overview with these sections:\n"
            "1. Topic Overview\n"
            "2. Important Concepts\n"
            "3. Key Findings and Developments\n"
            "4. Relevant Research Questions\n\n"
            "Be specific. Do not invent citations, statistics or paper titles. "
            "If you are unsure about a detail, say so. "
            "Keep the output under 700 words."
        ),
        expected_output=(
            "A structured research overview in Markdown with the four "
            "sections: Topic Overview, Important Concepts, Key Findings and "
            "Developments, Relevant Research Questions."
        ),
        agent=agent,
    )