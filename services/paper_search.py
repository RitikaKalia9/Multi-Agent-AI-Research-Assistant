"""Combined paper search: arXiv plus Tavily (limited to scholarly sites)."""

import json
import os
import re
import urllib.request
from difflib import SequenceMatcher
from typing import List, Tuple

from config import settings
from services import metadata
from services.arxiv_client import (
    ArxivError,
    Paper,
    _clean,
    _score,
    extract_keywords,
    search_arxiv,
    search_arxiv_queries,
)

TAVILY_URL = "https://api.tavily.com/search"
TAVILY_PAGE = 20  # Tavily returns at most 20 results per request
# Extra phrasings are only used when the first request does not return enough
TAVILY_QUERIES = ["{} research paper", "{} survey review", "{} journal study results"]

# Edit this list to suit your research field
SCHOLARLY_DOMAINS = [
    "aclanthology.org", "openreview.net", "proceedings.mlr.press",
    "proceedings.neurips.cc", "openaccess.thecvf.com", "dl.acm.org",
    "ieeexplore.ieee.org", "link.springer.com", "nature.com",
    "sciencedirect.com", "pmc.ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov",
    "mdpi.com", "frontiersin.org", "journals.plos.org",
]

# URL fragments of pages that are about a paper but are not the paper itself
SKIP_URL_PARTS = ["/review_report"]

# Page furniture that Tavily returns inside excerpts. It says nothing about the paper, but it
# distorts TF-IDF, embeddings and clustering (e.g. a theme named "Article / Access / Open").
_BOILERPLATE = [re.compile(pattern, re.IGNORECASE) for pattern in (
    r"<!--.*?-->",
    r"You have full access to this open access article",
    r"Ask a research question\b.*?(?=\[\.\.\.\]|$)",
    r"Get related insights from Springer Nature content\.?",
    r"\b(Download PDF|Save article|View saved research|Aims and scope|Submit manuscript|Explore all metrics|"
    r"Cite this article|Skip to main content|Show more|Open access|Check for updates|Share this article|"
    r"Request permissions|Rights and permissions)\b",
    r"\b[\d,]+\s+(Accesses|Citations|Altmetric|Views|Downloads)\b",
    r"\bPublished:\s*\d{1,2}\s+\w+\s+\d{4}\b",
    r"\bVolume\s+\d+,\s*article number\s+\d+(\s*\(\d{4}\))?",
    r"\bORCID:\s*\S+",
    r"This is a preview of subscription content[^.]*\.",
    r"\b(Access this chapter|Access this article|Subscribe and save|Buy Now|Log in via an institution)\b",
    r"Tax calculation will be finalised at checkout",
    r"Purchases are for personal use only",
)]


def clean_excerpt(text: str) -> str:
    """Remove website boilerplate from a search excerpt; the paper's own words stay."""
    for pattern in _BOILERPLATE:
        text = pattern.sub(" ", text)
    text = re.sub(r"(?:\s[-&|]\s)+(?=\s|$)", " ", text)  # separators left behind
    return re.sub(r"\s+", " ", text).strip(" -")


_SITE_SUFFIX = re.compile(
    r"\s+-\s+(ScienceDirect|SpringerLink|Springer|Nature|PubMed|PMC|MDPI|Frontiers)\s*$",
    re.IGNORECASE,
)


def _clean_title(title: str) -> str:
    """Drop site suffixes such as ' | IEEE Journals & Magazine | IEEE Xplore'."""
    title = re.split(r"\s+\|\s+", title)[0]
    return _SITE_SUFFIX.sub("", title).strip()


def _title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _clean_title(title).lower())


def _url_key(url: str) -> str:
    """Same page with http/https, www or a trailing slash gets the same key."""
    return re.sub(r"^https?://(www\.)?", "", url).rstrip("/").lower()


def _keys(p: Paper) -> set:
    """Every identifier under which this paper counts as a duplicate."""
    arxiv_id = p.arxiv_id or metadata.extract_arxiv_id(p.abs_url)
    keys = {
        ("doi", (p.doi or "").lower()),
        ("arxiv", re.sub(r"v\d+$", "", arxiv_id)),
        ("url", _url_key(p.abs_url)),
        ("title", _title_key(p.title)),
    }
    return {k for k in keys if k[1]}


def _near_title(a: str, b: str) -> bool:
    """Same long title up to a typo or plural (not two papers with similar wording)."""
    ka, kb = _title_key(a), _title_key(b)
    if min(len(ka), len(kb)) < 25 or abs(len(ka) - len(kb)) > 3:
        return False
    return SequenceMatcher(None, ka, kb).ratio() >= 0.97


def deduplicate(papers: List[Paper]) -> List[Paper]:
    """Drop repeats by DOI, arXiv ID, URL, title or near-identical title.

    The first copy and its source win.
    """
    seen, unique = {}, []
    for p in papers:
        keys = _keys(p)
        original = next((seen[k] for k in keys if k in seen), None)
        if original is None:
            original = next((u for u in unique if _near_title(p.title, u.title)), None)
        if original is None:
            unique.append(p)
            original = p
        else:  # keep any metadata that only the duplicate had
            original.doi = original.doi or p.doi
            original.venue = original.venue or p.venue
            original.authors = original.authors or p.authors
        seen.update({k: original for k in keys})
    return unique


def allocate(arxiv: List[Paper], web: List[Paper], limit: int) -> List[Paper]:
    """Half from each source; a shortfall in one is filled from the other."""
    web_take = min(len(web), max(limit // 2, limit - len(arxiv)))
    arxiv_take = min(len(arxiv), limit - web_take)
    return arxiv[:arxiv_take] + web[:web_take]


def _tavily_request(query: str, api_key: str) -> list:
    body = {
        "query": query[:400],
        "search_depth": "basic",
        "max_results": TAVILY_PAGE,
        "include_domains": SCHOLARLY_DOMAINS,
    }
    request = urllib.request.Request(
        TAVILY_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response).get("results", [])


def _to_paper(item: dict, keywords: List[str], min_relevance: float = 0.5):
    title = _clean_title(_clean(item.get("title")))
    url = item.get("url") or ""
    excerpt = re.sub(r"(^|\s)#{1,6}\s*", r"\1", _clean(item.get("content")))
    excerpt = re.sub(r"^\s*Abstract\s*:\s*", "", excerpt, flags=re.IGNORECASE).strip()
    excerpt = clean_excerpt(excerpt)
    if not (title and excerpt and url.startswith(("http://", "https://"))):
        return None
    if any(part in url for part in SKIP_URL_PARTS):
        return None
    # Markdown link syntax breaks on spaces and brackets
    url = url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")
    paper = Paper(
        arxiv_id=metadata.extract_arxiv_id(url),
        title=title,
        abstract=excerpt,
        doi=metadata.extract_doi(url) or None,
        abs_url=url,
        source="Web (Tavily)",
    )
    paper.relevance = _score(paper, keywords) if keywords else 0.0
    return paper if paper.relevance >= min_relevance else None


def _interleave(batches: List[List[Paper]]) -> List[Paper]:
    """Take results round-robin so no single query crowds out the others."""
    merged = []
    for rank in range(max((len(b) for b in batches), default=0)):
        merged += [b[rank] for b in batches if rank < len(b)]
    return merged


def search_tavily(topic: str, api_key: str, max_results: int = 10, expansion=None) -> List[Paper]:
    """Search the web with the topic and, if given, the LLM-suggested queries."""
    keywords = extract_keywords(topic)
    papers: List[Paper] = []
    # With expansion, the original phrasings stop at half so the expanded queries get room
    original_goal = max_results // 2 if expansion is not None else max_results
    for template in TAVILY_QUERIES:
        try:
            results = _tavily_request(template.format(topic), api_key)
        except Exception:
            if papers:  # keep what the earlier requests returned
                break
            raise
        found = [p for p in (_to_paper(r, keywords) for r in results) if p]
        papers = deduplicate(papers + found)
        if len(papers) >= original_goal:
            break
    if expansion is None:
        return papers[:max_results]

    batches = [papers]
    for query in expansion.queries:
        try:
            results = _tavily_request(f"{query} research paper", api_key)
        except Exception:  # noqa: BLE001 - one failed query must not lose the others
            continue
        # No keyword gate: these papers may use other wording. The hybrid ranker judges them.
        batches.append([p for p in (_to_paper(r, [], min_relevance=0.0) for r in results) if p])
    return deduplicate(_interleave(batches))[:max_results]


def search_papers(topic: str, max_results: int = None, expansion=None) -> Tuple[List[Paper], List[str]]:
    """Return (papers, warnings). A failing source never stops the run.

    With an `expansion` (LLM-suggested terms and queries) both sources are also searched
    with the extra queries and a larger candidate pool is returned (CANDIDATE_POOL_FACTOR
    x the limit). The hybrid ranker then picks the best `max_results` of them.
    """
    limit = max_results or settings.DEFAULT_PAPER_LIMIT
    use_expansion = expansion is not None and expansion.has_terms
    pool = limit * max(1, settings.CANDIDATE_POOL_FACTOR) if use_expansion else limit
    warnings, arxiv, web = [], [], []

    try:  # ask for the full pool so arXiv can cover a Tavily shortfall
        arxiv = deduplicate(search_arxiv(topic, max_results=pool))
    except ArxivError as e:
        warnings.append(f"arXiv unavailable ({e})")
    if use_expansion and expansion.queries:
        batches, errors = search_arxiv_queries(expansion.queries, per_query=max(8, min(20, limit)))
        warnings += errors
        arxiv = deduplicate(_interleave([arxiv] + batches))

    api_key = (os.getenv("TAVILY_API_KEY") or "").strip()
    if api_key:
        try:
            wanted = max(pool // 2, pool - len(arxiv)) + 3  # spares for duplicates
            if use_expansion:
                web = search_tavily(topic, api_key, max_results=wanted, expansion=expansion)
            else:
                web = search_tavily(topic, api_key, max_results=wanted)
        except Exception as e:  # noqa: BLE001 - web search is optional
            warnings.append(f"Tavily search failed ({e})")
    else:
        warnings.append("TAVILY_API_KEY not set; searching arXiv only")

    if settings.METADATA_LOOKUP:
        metadata.enrich(web)

    # arXiv goes first, so a paper found twice keeps its arXiv record and source
    unique = deduplicate(arxiv + web)
    unique, unusable = metadata.validate(unique)
    for p in unusable:
        warnings.append(f"Dropped a web result whose title could not be recovered ({p.abs_url})")
    arxiv = [p for p in unique if p.source == "arXiv"]
    web = [p for p in unique if p.source != "arXiv"]
    selected = allocate(arxiv, web, pool)
    if len(selected) < limit:
        warnings.append(f"Only {len(selected)} of {limit} requested papers were found")
    return selected, warnings
