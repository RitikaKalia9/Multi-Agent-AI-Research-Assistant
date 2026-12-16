"""Task for the Research Report Writer Agent."""

from typing import List

from crewai import Agent, Task

from services.report_builder import WRITTEN, missing_sections


def create_report_task(agent: Agent, context: List[Task]) -> Task:
    def guardrail(output):
        missing = missing_sections(output.raw)
        if missing:
            return (False, f"These required sections are missing or empty: {', '.join(missing)}")
        return (True, output.raw)

    return Task(
        description=(
            "Write the research report on the topic: {topic}\n\n"
            "Use only the context. Citation numbers refer to:\n{paper_index}\n\n"
            "Output a '# ' title line, then exactly these '## ' sections in order: "
            + ", ".join(WRITTEN) + ".\n\n"
            "Rules:\n"
            "- State as evidence only claims the fact check marked Verified or "
            "Partially supported (qualify the partial ones). Leave out Unsupported and "
            "Contradictory claims, or name them in Limitations.\n"
            "- Cite with [n]. Copy figures exactly, including what they count.\n"
            "- Mark your own inferences [AI interpretation].\n"
            "- Do not repeat a finding across sections or add unsupported content.\n"
            "- Do NOT write Research Methodology, Fact-Checking Results or References; "
            "they are added automatically.\n"
            "- No code block. About 1000 words."
        ),
        expected_output="A Markdown report with a title and all the listed sections.",
        agent=agent,
        context=context,
        guardrail=guardrail,
        guardrail_max_retries=1,
    )
