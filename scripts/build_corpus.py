"""List the arXiv and LessWrong corpus (SPEC.md, "Corpus") into data/corpus_<source>.jsonl, and save LessWrong post text while listing.

arXiv full text is fetched separately (fetch_text.py): the listing API returns only abstracts.
"""
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import requests
from bs4 import BeautifulSoup

from paths import CORPUS_START_DATE, DATA_DIR, FULLTEXT_DIR, USER_AGENT, fulltext_path, write_corpus

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_SUBJECT_TERMS = ["language model", "language models", "LLM", "LLMs", "AI agents", "AI systems",
                       "frontier models", "AI models"]
# Terms specific enough to stand alone, and broader ones that must co-occur with a safety word. arXiv's search
# stems its terms ("scheming" also matches "scheme"), so every result is re-checked against the literal terms.
ARXIV_SPECIFIC_TERMS = [
    "sandbagging", "alignment faking", "deceptive alignment", "strategic deception", "power-seeking",
    "self-preservation", "self-exfiltration", "shutdown resistance", "sycophancy", "reward hacking",
    "specification gaming", "agentic misalignment", "evaluation awareness", "dangerous capabilities",
    "alignment evaluation", "alignment evaluations", "safety evaluation", "safety evaluations", "insider threat",
]
ARXIV_BROAD_TERMS = ["scheming", "misalignment", "misaligned", "blackmail", "sabotage", "propensity", "propensities",
                     "oversight", "whistleblowing", "collusion", "situational awareness"]
ARXIV_SAFETY_WORDS = ["safety", "alignment", "deception", "deceptive", "risk", "risks"]
ARXIV_PAGE_SIZE = 200
ARXIV_DELAY_SECONDS = 4  # arXiv asks for at most one API request every 3 seconds
ARXIV_BACKOFF_SECONDS = 20
ARXIV_MAX_BACKOFF_SECONDS = 120
ARXIV_MAX_ATTEMPTS = 40
ARXIV_PAGE_CACHE_DIR = DATA_DIR / "arxiv_pages"
ATOM = {"a": "http://www.w3.org/2005/Atom"}

LW_GRAPHQL = "https://www.lesswrong.com/graphql"
LW_AI_TAG_ID = "sYm3HiWcfZvrGu3ui"  # the core "AI" tag; the judge decides which posts are in scope
LW_MIN_KARMA = 20
LW_PAGE_SIZE = 50
LW_THREADS = 8
LW_QUERY = """query($terms: JSON) { posts(input: {terms: $terms}) { results {
  _id title postedAt baseScore slug af user { displayName } contents { html } } } }"""


def arxiv_page(query: str, start: int) -> ET.Element:
    """One page of results, cached on disk so that an interrupted listing resumes where it stopped."""
    cache_path = ARXIV_PAGE_CACHE_DIR / f"{hashlib.sha1(f'{query}|{start}'.encode()).hexdigest()}.xml"
    if cache_path.exists():
        return ET.fromstring(cache_path.read_text())
    params = {"search_query": query, "start": start, "max_results": ARXIV_PAGE_SIZE,
              "sortBy": "submittedDate", "sortOrder": "ascending"}
    for attempt in range(ARXIV_MAX_ATTEMPTS):
        response = requests.get(ARXIV_API, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        if response.status_code == 200 and response.text.lstrip().startswith("<?xml"):
            time.sleep(ARXIV_DELAY_SECONDS)
            cache_path.write_text(response.text)
            return ET.fromstring(response.text)
        time.sleep(min(ARXIV_BACKOFF_SECONDS * (attempt + 1), ARXIV_MAX_BACKOFF_SECONDS))
    raise RuntimeError(f"arXiv kept refusing: {response.status_code} {response.text[:200]}")


def literal_matches(text: str, terms: list[str]) -> list[str]:
    return [term for term in terms if re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE)]


def any_of(terms: list[str]) -> str:
    return "(" + " OR ".join(f'abs:"{term}"' for term in terms) + ")"


def list_arxiv() -> dict[str, dict]:
    date_range = f"submittedDate:[{CORPUS_START_DATE.replace('-', '')}0000 TO 209901010000]"
    topics = f"({any_of(ARXIV_SPECIFIC_TERMS)} OR ({any_of(ARXIV_BROAD_TERMS)} AND {any_of(ARXIV_SAFETY_WORDS)}))"
    query = f"{any_of(ARXIV_SUBJECT_TERMS)} AND {topics} AND {date_range}"
    docs: dict[str, dict] = {}
    start = 0
    while True:
        page = arxiv_page(query, start)
        total = page.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults").text
        entries = page.findall("a:entry", ATOM)
        for entry in entries:
            title = " ".join(entry.find("a:title", ATOM).text.split())
            abstract = " ".join(entry.find("a:summary", ATOM).text.split())
            specific = literal_matches(f"{title} {abstract}", ARXIV_SPECIFIC_TERMS)
            broad = literal_matches(f"{title} {abstract}", ARXIV_BROAD_TERMS)
            if not specific and not (broad and literal_matches(abstract, ARXIV_SAFETY_WORDS)):
                continue
            arxiv_id = entry.find("a:id", ATOM).text.rsplit("/abs/", 1)[1].rsplit("v", 1)[0]
            docs[f"arxiv_{arxiv_id}"] = {
                "id": f"arxiv_{arxiv_id}", "source": "arxiv", "url": f"https://arxiv.org/abs/{arxiv_id}",
                "title": title, "date": entry.find("a:published", ATOM).text[:10],
                "abstract": abstract,
                "matched": specific + broad,
            }
        print(f"arxiv start={start} of {total}: {len(entries)} entries, {len(docs)} kept", flush=True)
        if len(entries) < ARXIV_PAGE_SIZE:
            break
        start += ARXIV_PAGE_SIZE
    return docs


def month_starts(first: str) -> list[str]:
    """The first day of every month from `first` to next month, as YYYY-MM-DD."""
    year, month = int(first[:4]), int(first[5:7])
    today = date.today()
    starts = []
    while (year, month) <= (today.year + (today.month == 12), today.month % 12 + 1):
        starts.append(f"{year}-{month:02d}-01")
        year, month = year + (month == 12), month % 12 + 1
    return starts


def lesswrong_month(after: str, before: str) -> list[dict]:
    docs = []
    offset = 0
    while True:
        terms = {"view": "new", "limit": LW_PAGE_SIZE, "offset": offset, "after": after, "before": before,
                 "filterSettings": {"tags": [{"tagId": LW_AI_TAG_ID, "filterMode": "Required"}]}}
        response = requests.post(LW_GRAPHQL, json={"query": LW_QUERY, "variables": {"terms": terms}},
                                 headers={"User-Agent": USER_AGENT}, timeout=120)
        response.raise_for_status()
        posts = response.json()["data"]["posts"]["results"]
        for post in posts:
            if post["baseScore"] < LW_MIN_KARMA or not post["contents"] or not post["contents"]["html"]:
                continue
            doc_id = f"lw_{post['_id']}"
            docs.append({
                "id": doc_id, "source": "lesswrong",
                "url": f"https://www.lesswrong.com/posts/{post['_id']}/{post['slug']}",
                "title": post["title"], "date": post["postedAt"][:10],
                "authors": [post["user"]["displayName"]] if post["user"] else [],
                "karma": post["baseScore"], "alignment_forum": post["af"],
            })
            fulltext_path(doc_id).write_text(BeautifulSoup(post["contents"]["html"], "lxml").get_text("\n"))
        if len(posts) < LW_PAGE_SIZE:
            print(f"lesswrong {after}: {len(docs)} kept", flush=True)
            return docs
        offset += LW_PAGE_SIZE


def list_lesswrong() -> dict[str, dict]:
    """Listed one month at a time, which keeps the API's offsets small and lets months run in parallel."""
    months = month_starts(CORPUS_START_DATE)
    with ThreadPoolExecutor(LW_THREADS) as pool:
        per_month = pool.map(lesswrong_month, months, months[1:])
        return {doc["id"]: doc for docs in per_month for doc in docs}


if __name__ == "__main__":
    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    ARXIV_PAGE_CACHE_DIR.mkdir(exist_ok=True)
    write_corpus("arxiv", list(list_arxiv().values()))  # pages cached, so this is instant on a rerun
    write_corpus("lesswrong", list(list_lesswrong().values()))
