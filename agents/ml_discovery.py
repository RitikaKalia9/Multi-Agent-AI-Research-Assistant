"""ML Research Discovery Agent: reads the retrieved papers and the scikit-learn results, writes the overview."""

from crewai import LLM, Agent


def create_ml_discovery_agent(llm: LLM) -> Agent:
    return Agent(
        role="ML Research Discovery Agent",
        goal=(
            "Explore the research topic using the papers retrieved from arXiv and "
            "the web, and the hybrid similarity and clustering results computed by "
            "scikit-learn and Sentence-Transformers, to produce an accurate research overview."
        ),
        backstory=(
            "You are a research specialist who works from computed evidence. You "
            "read the retrieved papers and the TF-IDF, embedding-similarity and "
            "K-Means results, organise them into clear sections, and are honest "
            "about uncertainty. You never invent scores, clusters, papers or "
            "citations."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )
