"""Task for the Fact Checker Agent."""

from typing import List

from crewai import Agent, Task


def create_fact_check_task(agent: Agent, context: List[Task]) -> Task:
    return Task(
        description=(
            "Review the research findings and the literature analysis in the "
            "context for the topic: {topic}\n\n"
            "Go through the key claims and classify each one as:\n"
            "- WELL-ESTABLISHED: widely accepted general knowledge\n"
            "- NEEDS VERIFICATION: plausible but unsourced, specific, or "
            "numerical\n"
            "- QUESTIONABLE: vague, overstated, or possibly wrong\n\n"
            "Also list any inconsistencies between the two inputs.\n\n"
            "IMPORTANT: You have no internet or external sources. Do NOT say "
            "any claim was 'verified' against external evidence. State "
            "clearly that this is an assessment based on general knowledge "
            "and internal consistency only. Keep it under 700 words."
        ),
        expected_output=(
            "A Markdown fact-check report with: a Claims Assessment table or "
            "list (claim, classification, reason), an Inconsistencies "
            "section, a Claims Requiring Verification section, and a note "
            "on the limits of this check."
        ),
        agent=agent,
        context=context,
    )