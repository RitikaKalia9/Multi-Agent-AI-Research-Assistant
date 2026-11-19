"""Task for the Literature Analyst Agent."""

from typing import List

from crewai import Agent, Task


def create_literature_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Using the research findings provided in the context, produce a "
            "literature analysis for the topic: {topic}\n\n"
            "Include these sections:\n"
            "1. Major Themes\n"
            "2. Trends and Developments\n"
            "3. Comparison of Approaches and Findings\n"
            "4. Research Gaps\n"
            "5. Limitations\n\n"
            "Base your analysis only on the provided findings. Do not invent "
            "papers, authors or statistics. Keep it under 700 words."
        ),
        expected_output=(
            "A structured literature analysis in Markdown with the five "
            "sections: Major Themes, Trends and Developments, Comparison of "
            "Approaches and Findings, Research Gaps, Limitations."
        ),
        agent=agent,
        context=context,
    )