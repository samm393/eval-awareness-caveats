import json
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EXPERIMENT_DIR / "data"
FULLTEXT_DIR = DATA_DIR / "fulltext"
FIGURES_DIR = EXPERIMENT_DIR / "figures"
SOURCES = ("arxiv", "lesswrong", "system_card")
KEYWORD_HITS_PATH = DATA_DIR / "keyword_hits.jsonl"
VERDICTS_PATH = DATA_DIR / "verdicts.jsonl"

CORPUS_START_DATE = "2022-01-01"
USER_AGENT = "eval-awareness-survey/0.1 (research script)"


def fulltext_path(doc_id: str) -> Path:
    return FULLTEXT_DIR / f"{doc_id.replace('/', '_')}.txt"


def corpus_path(source: str) -> Path:
    return DATA_DIR / f"corpus_{source}.jsonl"


def load_corpus() -> list[dict]:
    return [json.loads(line) for source in SOURCES for line in corpus_path(source).open()]


def write_corpus(source: str, docs: list[dict]) -> None:
    with corpus_path(source).open("w") as f:
        for doc in sorted(docs, key=lambda d: (d["date"], d["id"])):
            f.write(json.dumps(doc) + "\n")
    print(f"wrote {len(docs)} documents to {corpus_path(source)}", flush=True)
