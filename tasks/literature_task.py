"""Task for the Literature Analyst Agent."""

from typing import List

from crewai import Agent, Task


def create_literature_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Produce a comparative literature analysis for the topic: {topic}\n\n"
            "=== PAPERS ===\n{papers}\n=== END OF PAPERS ===\n\n"
            "Include:\n"
            "1. A comparison table with columns: Paper | Objective | Method/algorithm | "
            "Dataset | Metrics and results (the most relevant papers, at most 10). "
            "Write 'Not reported' when the abstract does not say.\n"
            "2. Common findings (cite numbers)\n"
            "3. Contradictory findings (write 'None evident from the abstracts' if so)\n"
            "4. Trends (use publication years)\n"
            "5. Limitations of individual studies\n"
            "6. Research gaps, each labelled either [Reported by paper n] or "
            "[AI interpretation], with the reason\n\n"
            "Rules: only cite paper numbers listed above. Never invent results, "
            "datasets or gaps. Copy figures exactly, including what they count. "
            "Only abstracts or excerpts are available. Maximum 650 words."
        ),
        expected_output="A Markdown comparative analysis with a table and labelled research gaps.",
        agent=agent,
        context=context,
    )
