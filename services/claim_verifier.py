"""Evidence checks done in code, so the LLM's opinion alone can never verify a claim.

The Fact Checker agent proposes a status and an exact quote for each claim. This
module confirms that the quote exists in a cited abstract, that every number in
the claim appears there with the same meaning, and downgrades the status if not.
The LLM's status is only ever lowered, never raised.
"""

import json
import re
from difflib import SequenceMatcher

from services.arxiv_client import STOPWORDS, paper_year

VERIFIED, PARTIAL, UNSUPPORTED, CONTRADICTORY = (
    "Verified", "Partially supported", "Unsupported", "Contradictory")
_STATUS = {"verified": VERIFIED, "partially_supported": PARTIAL, "partial": PARTIAL,
           "unsupported": UNSUPPORTED, "contradictory": CONTRADICTORY,
           "contradicted": CONTRADICTORY}

_CITATION = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3})*)\]")
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_.])(?<![A-Za-z]-)"  # skip GPT-4, COVID-19, F1
    r"(\d{1,3}(?:,\d{3})+|\d{1,3}(?:[\u202f\u00a0 ]\d{3})+(?![\d,])|\d+)(\.\d+)?"
    r"(?![A-Za-z0-9]|\.\d|-[A-Za-z]\b)"  # skip 3D, 3-D, 5-fold
    r"(\s*(?:%|percent\b|per cent\b))?"
    r"(\s*(?:thousand|million|billion)\b)?", re.I)
_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_APPROX = re.compile(r"(approximately|about|around|nearly|roughly|almost|~|\u2248)[\s*]*$", re.I)
# What the words in front of a figure say about it: ">87%" is satisfied by 87.6%
_COMPARATORS = (
    ("ge", re.compile(r"(at least|no fewer than|no less than|minimum of|\u2265|>=)[\s*]*$", re.I)),
    ("gt", re.compile(r"(more than|greater than|higher than|over|above|exceed\w*|beyond|>)[\s*]*$", re.I)),
    ("le", re.compile(r"(at most|up to|no more than|maximum of|\u2264|<=)[\s*]*$", re.I)),
    ("lt", re.compile(r"(less than|fewer than|lower than|under|below|<)[\s*]*$", re.I)),
)
_COMPARATOR_WORD = {"ge": "at least", "gt": "more than", "le": "at most", "lt": "less than"}
_YEAR_AFTER = re.compile(r"^[\s,]*(?:patients?|images?|samples?|cases?|papers?|articles?|studies|"
                         r"records?|subjects?|participants?|cohorts?|datasets?|scans?|users?)\b", re.I)
_STRONG = ("proves", "guarantees", "eliminates", "always", "never", "all", "completely",
           "outperforms all", "significantly", "dramatically")
_BREAK = {"and", "or", "of", "in", "on", "for", "with", "to", "from", "by", "at", "the", "a",
          "an", "that", "which", "were", "was", "are", "is", "than", "as", "across", "per"}


def citations(text: str) -> list:
    return [int(n) for group in _CITATION.findall(text) for n in group.split(",")]


def numbers(text: str) -> list:
    """Figures in the text, each with the noun phrase that follows it, its precision,
    any comparator in front of it ("more than", ">") and whether it is a calendar year."""
    text = _CITATION.sub(" ", text).translate(_DASHES)
    found = []
    for m in _NUMBER.finditer(text):
        value = float(re.sub(r"[,\s\u202f\u00a0]", "", m.group(1)) + (m.group(2) or ""))
        if m.group(4):
            value *= _SCALE[m.group(4).strip().lower()]
        phrase = []
        tail = re.match(r"[ \t-]*((?:[A-Za-z][A-Za-z-]*[ \t]*){0,3})", text[m.end():])
        for word in tail.group(1).lower().split():
            if word in _BREAK or (phrase and word.endswith("ed")):
                break
            phrase.append(word.rstrip("s"))
        before = text[max(0, m.start() - 24):m.start()]
        comparator = next((name for name, rx in _COMPARATORS if rx.search(before)), "")
        is_year = (not m.group(3) and not m.group(4) and "," not in m.group(1) and " " not in m.group(1) and not m.group(2)
                   and 1900 <= value <= 2100 and not _YEAR_AFTER.match(text[m.end():m.end() + 30]))
        found.append({"value": value, "percent": bool(m.group(3)),
                      "text": m.group(0).strip(), "phrase": phrase,
                      "decimals": len((m.group(2) or ".")[1:]), "comparator": comparator,
                      "year": is_year,
                      "approx": bool(_APPROX.search(before))})
    return found


def _fits(n: dict, s: dict) -> bool:
    """Does source figure `s` back claimed figure `n`?

    Yes when they are equal, when the claim is a bound the source satisfies ("more than 87%"
    and the source says 87.6%), or when the claim is the source rounded (or cut) to fewer
    decimals (87% for 87.6%). It is not enough to be merely close.
    """
    if s["percent"] != n["percent"]:
        return False
    a, b = n["value"], s["value"]
    if a == b:
        return True
    bound = n["comparator"]
    if bound == "gt":
        return b > a
    if bound == "ge":
        return b >= a
    if bound == "lt":
        return b < a
    if bound == "le":
        return b <= a
    return s["decimals"] > n["decimals"] and abs(a - b) < 10 ** -n["decimals"]


def _describe(n: dict) -> str:
    bound = _COMPARATOR_WORD.get(n["comparator"], "")
    return f"{bound} {n['text']}".strip()


def check_numbers(claim: str, evidence: str, year: str = "") -> list:
    """Return [(status, message)] for every figure the evidence does not back.

    Calendar years are not checked here: they describe when a paper appeared, not what it
    found, so `check_years` compares them with the papers' metadata instead.
    """
    source = [s for s in numbers(evidence)]
    problems = []
    for n in numbers(claim):
        if n["year"]:
            continue
        noun = n["phrase"][-1] if n["phrase"] else ""
        same_noun = [s for s in source if noun and noun in s["phrase"]]
        same_value = [s for s in source if s["value"] == n["value"]]
        if any(_fits(n, s) for s in (same_noun or source)):
            continue
        near = [s for s in same_noun if s["percent"] == n["percent"]
                and abs(s["value"] - n["value"]) <= 0.02 * max(n["value"], 1)]
        if near and n["approx"]:
            problems.append((PARTIAL, f"{n['text']} is only approximately the {near[0]['text']} in the source"))
        elif same_noun:
            figures = ", ".join(f"{s['text']} {' '.join(s['phrase'])}".strip() for s in same_noun[:3])
            message = f"Claim says {_describe(n)} {' '.join(n['phrase'])}; the source says {figures}"
            if same_value:
                other = same_value[0]
                message += f" ({other['text']} refers to {' '.join(other['phrase']) or 'something else'})"
            problems.append((CONTRADICTORY, message))
        elif same_value:
            if n["percent"] != same_value[0]["percent"]:
                problems.append((CONTRADICTORY,
                                 f"{n['text']} and {same_value[0]['text']} differ in unit (percentage vs count)"))
        else:
            close = [s for s in source if s["percent"] == n["percent"]
                     and abs(s["value"] - n["value"]) <= 0.05 * max(n["value"], 1)]
            if close and n["approx"]:
                problems.append((PARTIAL, f"{n['text']} is only approximately the {close[0]['text']} in the source"))
            elif n["comparator"] and any(s["percent"] == n["percent"] and not s["year"] for s in source):
                other = next(s for s in source if s["percent"] == n["percent"] and not s["year"])
                problems.append((CONTRADICTORY,
                                 f"Claim says {_describe(n)} but the source says {other['text']}"))
            elif close and not n["comparator"]:
                problems.append((CONTRADICTORY,
                                 f"Claim says {n['text']} but the source says {close[0]['text']}"))
            elif close:
                problems.append((CONTRADICTORY,
                                 f"Claim says {_describe(n)} but the source says {close[0]['text']}"))
            else:
                problems.append((UNSUPPORTED,
                                 f"The figure {n['text']} does not appear in the cited abstract"))
    return problems


_RANGE = re.compile(r"(?<!\d)((?:19|20)\d\d)\s*-\s*((?:19|20)\d\d)(?!\d)")


def check_years(text: str, papers: list, refs: list) -> list:
    """Return [(status, message)] for years the paper metadata and sources cannot explain.

    One cited paper: the year must be that paper's year (or appear in its abstract). Several
    cited papers, or none: the year must at least belong to a retrieved paper, because a
    sentence such as "from early GANs (2017) to reviews (2023-2026)" spans many papers.
    A period such as "2019-2022" is fine when a cited paper (or, with several citations or
    none, any retrieved paper) was published inside it.
    """
    text = text.translate(_DASHES)
    source_years = {int(n["value"]) for n in numbers(_source_text(papers, refs)) if n["year"]}
    own = {int(paper_year(papers[r - 1])) for r in refs if paper_year(papers[r - 1])}
    corpus = {int(paper_year(p)) for p in papers if paper_year(p)}
    problems = []
    for a, b in _RANGE.findall(text):
        a, b = int(a), int(b)
        pool = own or corpus if len(refs) == 1 else own | corpus
        if pool and not any(a <= y <= b for y in pool | source_years):
            problems.append((PARTIAL, f"No cited paper was published in {a}-{b}"))
    years = [int(n["value"]) for n in numbers(_RANGE.sub(" ", text)) if n["year"]]
    for y in dict.fromkeys(years):
        allowed = own | source_years if len(refs) == 1 else own | source_years | corpus
        if y in allowed:
            continue
        if len(refs) == 1:
            known = ", ".join(sorted(map(str, own))) or "unavailable"
            problems.append((PARTIAL, f"Year {y} does not match paper [{refs[0]}], whose year is {known} "
                                      "in the reference list"))
        else:
            problems.append((PARTIAL, f"Year {y} is not the publication year of any retrieved paper"))
    return problems


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9%]+", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())))


def _content(text: str) -> set:
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in STOPWORDS}


def _quote_share(quote: str, sentence: str) -> float:
    """Share of the quote's words that appear, in order, in the sentence (1.0 = verbatim)."""
    a, b = _norm(quote).split(), _norm(sentence).split()
    if not a or not b:
        return 0.0
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(block.size for block in blocks) / len(a)


def clean_abstract(paper) -> str:
    """Abstract without the page title and "Abstract" label that web excerpts start with."""
    text = (paper.abstract or "").strip()
    title = (paper.title or "").strip().rstrip(".")
    if title and text.lower().startswith(title.lower()):
        text = text[len(title):].lstrip(" .:-")
    return re.sub(r"^Abstract\b\s*:?\s*", "", text, flags=re.I)


def best_sentence(claim: str, papers: list, refs: list):
    """The abstract sentence of a cited paper that shares most content words with the claim.

    Returns (paper number, sentence, share of the claim's words found), or (0, "", 0.0).
    """
    words = _content(claim)
    best = (0, "", 0.0)
    if not words:
        return best
    for n in refs:
        for sentence in re.split(r"(?<=[.!?])\s+", clean_abstract(papers[n - 1])):
            overlap = len(words & _content(sentence)) / len(words)
            if overlap > best[2]:
                best = (n, sentence.strip(), overlap)
    return best


def _source_text(papers, refs) -> str:
    return " ".join(f"{papers[n - 1].title}. {papers[n - 1].abstract}" for n in refs)


def verify_claim(claim: str, status: str, cited: list, quote: str, papers: list) -> dict:
    status = _STATUS.get(str(status).strip().lower().replace(" ", "_"), UNSUPPORTED)
    refs = sorted({n for n in cited + citations(claim) if 1 <= n <= len(papers)})
    notes = []
    worst = [VERIFIED, PARTIAL, UNSUPPORTED, CONTRADICTORY]

    def lower(to, why):
        nonlocal status
        if worst.index(to) > worst.index(status):
            status = to
        notes.append(why)

    bad = sorted({n for n in cited + citations(claim) if not 1 <= n <= len(papers)})
    if bad:
        lower(UNSUPPORTED, f"Cites paper(s) {bad} that were not retrieved")

    evidence = ""
    if not refs:
        lower(UNSUPPORTED, "No retrieved paper is cited, so it cannot be verified")
    else:
        needle = _norm(quote)
        holder = next((n for n in refs if len(needle.split()) >= 4
                       and needle in _norm(_source_text(papers, [n]))), None)
        if holder:
            evidence = f'[{holder}] "{quote.strip()}"'
            words = _content(claim)
            if words and len(words & _content(quote)) / len(words) < 0.5:
                lower(PARTIAL, "The quoted passage covers little of the claim")
        elif status != CONTRADICTORY:
            # The agent's quote is not word for word in the abstract. Look for the abstract
            # sentence that actually carries the claim before giving up on it.
            n, sentence, overlap = best_sentence(claim, papers, refs)
            misquote = _quote_share(quote, sentence) >= 0.75
            if sentence and overlap >= 0.4 and misquote:
                evidence = f'[{n}] "{sentence}"'  # the agent's quote was slightly off, the passage is real
                notes.append("Quote corrected to the exact sentence of the abstract")
            elif sentence and overlap >= 0.6:
                evidence = f'[{n}] "{sentence}"'
                lower(PARTIAL, "The agent's quote is not in the abstract; the closest abstract sentence is shown")
            else:
                lower(UNSUPPORTED, "No matching passage was found in the cited abstract")
        source = _source_text(papers, refs)
        for level, why in check_numbers(claim, source):
            lower(level, why)
        for level, why in check_years(claim, papers, refs):
            lower(level, why)
        strong = [w for w in _STRONG if re.search(rf"\b{w}\b", claim, re.I)
                  and not re.search(rf"\b{w}\b", source, re.I)]
        if strong and status == VERIFIED:
            lower(PARTIAL, f"Possibly exaggerated: '{strong[0]}' is not in the source")

    if status == VERIFIED:
        notes.append("Quote and figures match the cited abstract")
    elif not notes:
        notes.append("Judgement of the Fact Checker agent")
    return {"claim": claim.strip(), "status": status, "refs": refs,
            "evidence": evidence or "No supporting passage available", "note": "; ".join(notes)}


def verify_fact_check(raw: str, papers: list) -> list:
    """Parse the agent's JSON and validate each claim. Raises ValueError if unusable."""
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        claims = json.loads(match.group(0))["claims"] if match else None
        _SELF = re.compile(r"\b(silhouette|k-?means|cluster(?:ing|s)? of (?:the )?(?:literature|papers)|"
                           r"hybrid (?:similarity|ranking)|tf-?idf)\b", re.I)
        claims = [c for c in claims
                  if not (_SELF.search(str(c.get("claim", ""))) and not citations(str(c.get("claim", "")))
                          and not str(c.get("papers", "")).strip("[] "))]  # about the pipeline, not the literature
        results = [
            verify_claim(str(c["claim"]), c.get("status", ""),
                         [int(x) for x in re.findall(r"\d+", str(c.get("papers", "")))],
                         str(c.get("quote") or ""), papers)
            for c in claims if str(c.get("claim", "")).strip()
        ]
    except (TypeError, KeyError, ValueError, AttributeError) as e:
        raise ValueError(f"Reply with only the JSON object described in the task ({e}).") from e
    if not results:
        raise ValueError("No claims were listed. Check the important factual claims.")
    return results


def audit_report(body: str, papers: list):
    """Check figures and citation numbers in the written report itself.

    Returns (body with failing sentences marked, list of issues).
    """
    issues, lines = [], []
    for line in body.split("\n"):
        if line.lstrip().startswith("#"):
            lines.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z(*])", line)
        for i, sentence in enumerate(sentences):
            cited = citations(sentence)
            invalid = sorted({n for n in cited if not 1 <= n <= len(papers)})
            refs = [n for n in cited if 1 <= n <= len(papers)]
            problems = [f"Citation {invalid} does not match any retrieved paper"] if invalid else []
            plain = re.sub(r"^\s*\d+[.)]\s+", "", sentence)  # list numbering
            if refs:
                problems += [m for _, m in check_numbers(plain, _source_text(papers, refs))]
                problems += [m for _, m in check_years(plain, papers, sorted(set(refs)))]
            else:
                loose = [n for n in numbers(plain) if (n["percent"] or n["value"] >= 100) and not n["year"]]
                if loose:
                    owners = [i for i, p in enumerate(papers, 1)
                              if all(check_numbers(f"{n['text']} {' '.join(n['phrase'])}", _source_text(papers, [i])) == []
                                     for n in loose)]
                    problems.append("Numerical statement without a citation"
                                    + (f" (the figure appears in "
                                       f"{''.join(f'[{i}]' for i in owners[:3])}; cite it)" if owners else ""))
            if problems:
                issues.append({"sentence": re.sub(r"\*+", "", sentence).strip(" -|"),
                               "problem": "; ".join(problems)})
                for n in invalid:
                    sentence = sentence.replace(f"[{n}]", "[citation removed]")
                if "[Needs verification]" not in sentence and not line.lstrip().startswith("|"):
                    sentence += " [Needs verification]"
                sentences[i] = sentence
        lines.append(" ".join(sentences))
    return "\n".join(lines), issues
