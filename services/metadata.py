"""Real bibliographic metadata for web results (Crossref, then Europe PMC) plus validation.

Nothing is guessed: a record is used only when it provably belongs to the page. That means
either its DOI / PubMed ID was taken from the page URL, or its title matches the page title.
Fields that cannot be found stay empty and are shown as "unavailable", and `validate`
lists every paper whose metadata is incomplete or inconsistent so the report can say so.
"""

import html
import json
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from difflib import SequenceMatcher

from services.arxiv_client import Paper, _clean

CROSSREF = "https://api.crossref.org/works"
EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
USER_AGENT = "multi-agent-research-assistant/0.4 (college project)"
_DOI = re.compile(r"10\.\d{4,9}/[^\s?#&\"<>]+")
_ARXIV = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
_PMID = re.compile(r"pubmed\.ncbi\.nlm\.nih\.gov/(\d{5,9})", re.I)
_PMCID = re.compile(r"pmc\.ncbi\.nlm\.nih\.gov/articles/(PMC\d+)", re.I)

# Publisher site -> DOI prefix, used to narrow a Crossref title search
_PUBLISHER_PREFIX = {
    "mdpi.com": "10.3390", "frontiersin.org": "10.3389", "nature.com": "10.1038",
    "link.springer.com": "10.1007", "sciencedirect.com": "10.1016", "ieeexplore.ieee.org": "10.1109",
    "dl.acm.org": "10.1145", "journals.plos.org": "10.1371", "aclanthology.org": "10.18653",
}
# Page titles that are the name of the site, not of the paper
_SITE_NAMES = {
    "frontiers", "frontiers in medicine", "nature", "springer", "springerlink", "springer nature",
    "sciencedirect", "mdpi", "pubmed", "pmc", "pubmed central", "plos", "plos one", "ieee xplore",
    "ieee", "acm digital library", "acm", "wiley", "wiley online library", "taylor francis online",
    "oxford academic", "bmc", "jmir", "elsevier", "openreview", "home", "article", "abstract",
    "full text", "untitled", "just a moment", "access denied", "redirecting", "error",
}


def extract_arxiv_id(url: str) -> str:
    match = _ARXIV.search(url or "")
    return match.group(1) if match else ""


def extract_doi(url: str) -> str:
    """DOI embedded in a publisher URL, or '' when there is none."""
    url = urllib.parse.unquote(url or "")
    nature = re.search(r"nature\.com/articles/(s\d{5}-[\w-]+)", url)
    if nature:
        return f"10.1038/{nature.group(1)}"
    match = _DOI.search(url)
    if not match:
        return ""
    return re.sub(r"(/(full|pdf|abstract|epub)|\.pdf)$", "", match.group(0).rstrip("/.)"))


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def titles_match(a: str, b: str, threshold: float = 0.93) -> bool:
    return SequenceMatcher(None, _norm(a), _norm(b)).ratio() >= threshold


def is_generic_title(title: str, url: str = "") -> bool:
    """True for a "title" that names the website (e.g. "Frontiers") instead of the paper."""
    t = _norm(title)
    if not t or t in _SITE_NAMES:
        return True
    host = re.sub(r"^www\.", "", urllib.parse.urlparse(url or "").netloc.lower())
    label = host.split(".")[0] if host else ""
    words = t.split()
    return len(words) <= 2 and bool(label) and (t.replace(" ", "") == label or label.startswith(t.replace(" ", "")))


def _get(url: str, retries: int = 2) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)
        except Exception:  # noqa: BLE001 - retried once, then the caller decides
            if attempt == retries - 1:
                raise
            time.sleep(1.5)


def _title_of(record: dict) -> str:
    return _clean(html.unescape(re.sub(r"<[^>]+>", " ", (record.get("title") or [""])[0])))


def _crossref_by_doi(doi: str):
    return _get(f"{CROSSREF}/{urllib.parse.quote(doi)}")["message"]


def _crossref_by_title(paper: Paper):
    params = {"query.bibliographic": paper.title, "rows": 5}
    host = re.sub(r"^www\.", "", urllib.parse.urlparse(paper.abs_url or "").netloc.lower())
    prefix = next((p for site, p in _PUBLISHER_PREFIX.items() if host.endswith(site)), "")
    if prefix:  # the publisher is known from the URL, so only its own DOIs can be the paper
        params["filter"] = f"prefix:{prefix}"
    items = _get(f"{CROSSREF}?{urllib.parse.urlencode(params)}")["message"].get("items", [])
    return next((i for i in items if titles_match(paper.title, _title_of(i), 0.9)), None)


def _europepmc(query: str):
    params = urllib.parse.urlencode({"query": query, "format": "json", "resultType": "core", "pageSize": 1})
    results = _get(f"{EUROPEPMC}?{params}").get("resultList", {}).get("result", [])
    return results[0] if results else None


class _CitationMeta(HTMLParser):
    """Collects the <meta name="citation_*"> tags that scholarly publishers put in every page."""

    def __init__(self):
        super().__init__()
        self.tags = {}

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            a = dict(attrs)
            name = (a.get("name") or "").lower()
            if name.startswith("citation_") and a.get("content"):
                self.tags.setdefault(name, []).append(html.unescape(a["content"]).strip())


def _page_html(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read(400_000).decode("utf-8", "replace")


def _from_page_meta(paper: Paper) -> bool:
    """Last resort: the page's own citation_* tags (PMLR, ACL, many journals). Never guessed:
    used only when the page's citation_title is this paper's title."""
    parser = _CitationMeta()
    parser.feed(_page_html(paper.abs_url))
    tags = parser.tags
    found = (tags.get("citation_title") or [""])[0]
    if not found or not (titles_match(paper.title, found, 0.9) or is_generic_title(paper.title, paper.abs_url)):
        return False
    if is_generic_title(paper.title, paper.abs_url):
        paper.title = _clean(found)
    authors = []
    for name in tags.get("citation_author", []):
        if "," in name:  # "Naseer, Muhammad" -> "Muhammad Naseer"
            last, _, first = name.partition(",")
            name = f"{first.strip()} {last.strip()}"
        authors.append(_clean(name))
    paper.authors = paper.authors or authors
    date = next((tags[k][0] for k in ("citation_publication_date", "citation_date", "citation_online_date")
                 if tags.get(k)), "")
    year = re.search(r"(19|20)\d\d", date)
    if year and not re.match(r"(19|20)\d\d", paper.published or ""):
        paper.published = year.group(0)
    venue = next((tags[k][0] for k in ("citation_journal_title", "citation_conference_title",
                                       "citation_conference", "citation_inbook_title") if tags.get(k)), "")
    paper.venue = paper.venue or _clean(venue)
    paper.doi = paper.doi or (tags.get("citation_doi") or [None])[0]
    return True


def lookup(paper: Paper) -> Paper:
    """Fill title (if generic), authors, year, venue and DOI in place. Failures change nothing."""
    generic = is_generic_title(paper.title, paper.abs_url)
    attempts = []
    if paper.doi:
        attempts.append(lambda: _from_crossref(paper, _crossref_by_doi(paper.doi), by_id=True))
    pmid, pmcid = _PMID.search(paper.abs_url or ""), _PMCID.search(paper.abs_url or "")
    if pmid or pmcid:
        query = f"EXT_ID:{pmid.group(1)} AND SRC:MED" if pmid else f"PMCID:{pmcid.group(1)}"
        attempts.append(lambda: _from_europepmc(paper, _europepmc(query)))
    if not generic:  # a title search is only trustworthy with a real title
        attempts.append(lambda: _from_crossref(paper, _crossref_by_title(paper), by_id=False))
    for attempt in attempts:
        try:
            if attempt():
                break
        except Exception as e:  # noqa: BLE001 - metadata is a bonus, never fatal
            print(f"[METADATA] {type(e).__name__} for {paper.title[:60]!r}")
    if (not paper.authors or not re.match(r"(19|20)\d\d", paper.published or "")) and paper.abs_url.startswith("http") \
            and not paper.arxiv_id:
        try:
            _from_page_meta(paper)
        except Exception as e:  # noqa: BLE001 - paywalls, timeouts: leave the fields unavailable
            print(f"[METADATA] page tags unavailable ({type(e).__name__}) for {paper.title[:60]!r}")
    return paper


def _from_crossref(paper: Paper, record, by_id: bool) -> bool:
    if not record:
        return False
    found = _title_of(record)
    if titles_match(paper.title, found, 0.9 if by_id else 0.93):
        pass
    elif by_id and is_generic_title(paper.title, paper.abs_url) and found:
        paper.title = found  # the DOI came from the page URL, so this IS the page's paper
    else:
        return False
    _apply(paper, record)
    return True


def _from_europepmc(paper: Paper, record) -> bool:
    if not record:
        return False
    found = _clean(html.unescape(re.sub(r"<[^>]+>", " ", record.get("title", ""))))
    if is_generic_title(paper.title, paper.abs_url) and found:
        paper.title = found.rstrip(".")  # the ID came from the page URL, so the record is this page's paper
    authors = [a.strip() for a in (record.get("authorString") or "").rstrip(".").split(",") if a.strip()]
    paper.authors = authors or paper.authors
    if record.get("pubYear"):
        paper.published = str(record["pubYear"])
    venue = (record.get("journalInfo") or {}).get("journal", {}).get("title") or record.get("journalTitle")
    paper.venue = _clean(venue or "") or paper.venue
    paper.doi = record.get("doi") or paper.doi
    abstract = _clean(html.unescape(re.sub(r"<[^>]+>", " ", record.get("abstractText", ""))))
    if len(abstract) > len(paper.abstract):
        paper.abstract = abstract
    return True


def _apply(paper: Paper, record: dict) -> None:
    names = [_clean(f"{a.get('given', '')} {a.get('family', '')}") or a.get("name", "")
             for a in record.get("author", [])]
    paper.authors = [n for n in names if n] or paper.authors
    date = (record.get("published") or record.get("issued") or {}).get("date-parts", [[None]])[0]
    if date and date[0]:
        paper.published = "-".join(f"{part:02d}" for part in date)
    paper.venue = _clean(html.unescape((record.get("container-title") or [""])[0])) or paper.venue
    paper.doi = record.get("DOI") or paper.doi
    abstract = _clean(html.unescape(re.sub(r"<[^>]+>", " ", record.get("abstract", ""))))
    abstract = re.sub(r"^Abstract\s*:?\s*", "", abstract, flags=re.I)
    if len(abstract) > len(paper.abstract):  # a full abstract beats a search snippet
        paper.abstract = abstract


def enrich(papers):
    if papers:
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lookup, papers))
    return papers


# ------------------------------------------------------------------ validation

def _year(paper: Paper) -> int:
    match = re.match(r"(19|20)\d\d", paper.published or "")
    return int(match.group(0)) if match else 0


def validate(papers, today_year: int = 0):
    """Check every paper's metadata against itself. Returns (usable papers, dropped papers).

    Repairs only what an identifier proves (an arXiv ID fixes the year). Everything else
    is recorded in `paper.metadata_issues` for the report. A paper whose title is still the
    name of a website cannot be cited and is dropped.
    """
    today_year = today_year or time.gmtime().tm_year
    usable, dropped = [], []
    for p in papers:
        p.metadata_issues = []
        if is_generic_title(p.title, p.abs_url):
            p.metadata_issues.append(f'title "{p.title}" names the website, not the paper, and could not be recovered')
            dropped.append(p)
            continue
        arxiv_id = p.arxiv_id or extract_arxiv_id(p.abs_url)
        match = re.match(r"(\d{2})(\d{2})\.\d{4,5}", arxiv_id)
        if match:
            id_year = 2000 + int(match.group(1))
            if not _year(p):
                p.published = f"{id_year}-{match.group(2)}"  # the arXiv ID encodes the first submission
            elif _year(p) != id_year and not p.venue:
                p.metadata_issues.append(f"year {_year(p)} disagrees with arXiv ID {arxiv_id} ({id_year})")
        doi_year = re.search(r"[./-]((?:19|20)\d\d)[./-]", (p.doi or "") + "/")
        if doi_year and _year(p) and abs(int(doi_year.group(1)) - _year(p)) > 1 and not p.arxiv_id:
            p.metadata_issues.append(f"year {_year(p)} disagrees with the year in DOI {p.doi}")
        if _year(p) and _year(p) > today_year + 1:
            p.metadata_issues.append(f"year {_year(p)} is in the future")
        if not p.authors:
            p.metadata_issues.append("authors unavailable")
        if not _year(p):
            p.metadata_issues.append("year unavailable")
        if not p.venue and not p.arxiv_id:
            p.metadata_issues.append("venue unavailable")
        if not p.doi and not p.arxiv_id:
            p.metadata_issues.append("DOI unavailable")
        usable.append(p)
    return usable, dropped
