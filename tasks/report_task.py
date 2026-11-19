"""Task for the Research Report Writer Agent."""

from typing import List

from crewai import Agent, Task


def create_report_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Write the final research report on the topic: {topic}\n\n"
            "Use the research findings, literature analysis and fact-check "
            "results from the context. The report must contain these "
            "sections, in order:\n"
            "1. Title\n"
            "2. Introduction\n"
            "3. Research Overview\n"
            "4. Literature Review\n"
            "5. Key Findings\n"
            "6. Research Gaps\n"
            "7. Limitations\n"
            "8. Claims Requiring Further Verification\n"
            "9. Conclusion\n\n"
            "Mark any claim the Fact Checker flagged with '[Needs "
            "verification]'. Do not add new facts, statistics or citations "
            "that are not in the context. Do not wrap the report in a code "
            "block."
        ),
        expected_output=(
            "A complete, well-formatted Markdown research report containing "
            "all nine sections, with unverified claims clearly marked."
        ),
        agent=agent,
        context=context,
    )