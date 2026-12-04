"""List the labs' system cards and model cards for language models into data/corpus_system_card.jsonl and save
their text. Anthropic, OpenAI and Google DeepMind each publish an index page; OpenAI's starts in 2025, so its earlier
cards are listed by hand below.
"""
import html
import io
import re
from datetime import datetime

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from paths import FULLTEXT_DIR, fulltext_path, write_corpus

BROWSER_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) research-script"  # the labs' sites refuse non-browser agents
ANTHROPIC_INDEX = "https://www.anthropic.com/system-cards"
OPENAI_INDEX = "https://deploymentsafety.openai.com"
GOOGLE_INDEX = "https://modelcards.withgoogle.com/model-cards"
# OpenAI system cards from before its index page starts: (title, publication date, PDF).
OPENAI_EARLIER_CARDS = [
    ("GPT-4 System Card", "2023-03-23", "https://cdn.openai.com/papers/gpt-4-system-card.pdf"),
    ("GPT-4o System Card", "2024-08-08", "https://cdn.openai.com/gpt-4o-system-card.pdf"),
    ("OpenAI o1-preview System Card", "2024-09-12", "https://cdn.openai.com/o1-preview-system-card-20240917.pdf"),
    ("OpenAI o1 System Card", "2024-12-05", "https://cdn.openai.com/o1-system-card-20241205.pdf"),
    ("OpenAI o3-mini System Card", "2025-01-31", "https://cdn.openai.com/o3-mini-system-card-feb10.pdf"),
    ("OpenAI GPT-4.5 System Card", "2025-02-27", "https://cdn.openai.com/gpt-4-5-system-card-2272025.pdf"),
    ("OpenAI o3 and o4-mini System Card", "2025-04-16",
     "https://cdn.openai.com/pdf/2221c875-02dc-4789-800b-e7758f3722c1/o3-and-o4-mini-system-card.pdf"),
]
# Cards for models that are not general language models (image, video, audio, robotics, classifiers).
NOT_A_LANGUAGE_MODEL = re.compile(r"image|sora|classifier|audio|live|veo|lyria|genie|robotics|imagen|nano-banana|"
                                  r"omni|embedding", re.IGNORECASE)
GOOGLE_DATE = re.compile(r"(?:published|updated|release)[^\n]{0,40}?((?:January|February|March|April|May|June|July|"
                         r"August|September|October|November|December),? (?:\d{1,2}, )?\d{4})", re.IGNORECASE)


def get(url: str) -> requests.Response:
    response = requests.get(url, headers={"User-Agent": BROWSER_USER_AGENT}, timeout=180)
    response.raise_for_status()
    if response.headers["content-type"].startswith("text/html"):
        response.encoding = "utf-8"  # requests otherwise guesses Latin-1 for pages that omit the charset
    return response


def document_text(url: str) -> str:
    response = get(url)
    if response.headers["content-type"].startswith("application/pdf"):
        return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(response.content)).pages)
    soup = BeautifulSoup(response.text, "lxml")
    return (soup.find("main") or soup.body).get_text("\n")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def parse_date(text: str) -> str:
    for fmt in ("%B %d, %Y", "%B %Y", "%B, %Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    raise ValueError(f"unrecognised date {text!r}")


def list_anthropic() -> list[dict]:
    """Index entries read "<model> | <Month YYYY> | Read system card"; the day is not given, so it is set to the 1st."""
    soup = BeautifulSoup(get(ANTHROPIC_INDEX).text, "lxml")
    cards = []
    for link in soup.find_all("a", href=True):
        if "Read system card" not in link.get_text():
            continue
        entry = link.parent.parent.parent.parent.get_text("|", strip=True).split("|")
        title, month = entry[0], entry[1]
        cards.append({"lab": "Anthropic", "title": f"{title} system card", "date": parse_date(month), "url": link["href"]})
    return cards


def list_openai() -> list[dict]:
    page = html.unescape(get(OPENAI_INDEX).text)
    entries = re.findall(r'"title":\[0,"([^"]+)"\],"date":\[0,"(\d{4}-\d{2}-\d{2})"\],"href":\[0,"(/[^"]+)"\]', page)
    cards = [{"lab": "OpenAI", "title": title, "date": date, "url": OPENAI_INDEX + href} for title, date, href in entries]
    return cards + [{"lab": "OpenAI", "title": title, "date": date, "url": url} for title, date, url in OPENAI_EARLIER_CARDS]


def list_google() -> list[dict]:
    """Gemini model cards. The index gives no titles or dates, so the title is taken from the URL here and the date
    from the card's own text in main()."""
    soup = BeautifulSoup(get(GOOGLE_INDEX).text, "lxml")
    urls = {link["href"].split("#")[0] for link in soup.find_all("a", href=True)
            if "View model card" in link.get_text() and re.search(r"gemini[-_]", link["href"], re.IGNORECASE)
            and "report" not in link["href"]}  # the Gemini 1 and 1.5 entries are technical reports, not cards
    cards = []
    for url in sorted(urls):
        name = url.rstrip("/").rsplit("/", 1)[1].removesuffix(".pdf").removesuffix("-Model-Card")
        cards.append({"lab": "Google DeepMind", "title": f"{name.replace('-', ' ').replace('_', ' ')} model card",
                      "date": None, "url": url})
    return cards


if __name__ == "__main__":
    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    docs = []
    for card in list_anthropic() + list_openai() + list_google():
        if NOT_A_LANGUAGE_MODEL.search(card["title"] + card["url"]):
            continue
        card |= {"id": f"card_{slug(card['lab'])}_{slug(card['title'])}", "source": "system_card"}
        text = document_text(card["url"])
        if card["date"] is None:
            found = GOOGLE_DATE.search(" ".join(text.split()))  # PDF text has irregular spacing
            assert found, f"no date in {card['url']}"
            card["date"] = parse_date(found.group(1))
        fulltext_path(card["id"]).write_text(text, errors="replace")
        print(f"{card['date']} {card['lab']}: {card['title']} ({len(text)} chars)", flush=True)
        docs.append(card)
    assert len({d["id"] for d in docs}) == len(docs), "duplicate card ids"
    write_corpus("system_card", docs)
