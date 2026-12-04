"""Fetch full text for the arXiv documents in the corpus: the HTML version when arXiv has one, else the PDF.

Resumable: documents whose text file exists are skipped. LessWrong text is saved by build_corpus.py.
"""
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from paths import USER_AGENT, fulltext_path, load_corpus

FETCH_THREADS = 4
DELAY_SECONDS = 1.0  # per thread
MIN_PLAUSIBLE_PAPER_CHARS = 5000


def get(url: str) -> requests.Response:
    for attempt in range(6):
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=120)
        time.sleep(DELAY_SECONDS * (attempt + 1))
        if response.status_code in (200, 404):
            return response
    raise RuntimeError(f"{url}: {response.status_code}")


def html_text(arxiv_id: str) -> str | None:
    response = get(f"https://arxiv.org/html/{arxiv_id}")
    if response.status_code == 404:
        return None
    article = BeautifulSoup(response.text, "lxml").find("article")
    return article.get_text(" ") if article else None


def pdf_text(arxiv_id: str) -> str | None:
    """None when arXiv has no PDF, which is the case for withdrawn papers."""
    response = get(f"https://export.arxiv.org/pdf/{arxiv_id}")
    if response.status_code == 404:
        return None
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(response.content)).pages)


def fetch(doc: dict) -> str:
    arxiv_id = doc["id"].removeprefix("arxiv_")
    text = html_text(arxiv_id)
    how = "html"
    if text is None or len(text) < MIN_PLAUSIBLE_PAPER_CHARS:
        text, how = pdf_text(arxiv_id), "pdf"
    if text is None:
        return f"{doc['id']} UNAVAILABLE (no HTML or PDF)"
    # PDF extraction can emit lone surrogates for math glyphs, which UTF-8 cannot encode.
    fulltext_path(doc["id"]).write_text(text, errors="replace")
    return f"{doc['id']} {how} {len(text)} chars"


if __name__ == "__main__":
    docs = load_corpus()
    todo = [d for d in docs if d["source"] == "arxiv" and not fulltext_path(d["id"]).exists()]
    print(f"{len(todo)} arXiv documents to fetch", flush=True)
    with ThreadPoolExecutor(FETCH_THREADS) as pool:
        for i, line in enumerate(pool.map(fetch, todo)):
            print(i, line, flush=True)
