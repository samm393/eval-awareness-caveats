"""Find passages that may be about eval awareness. The patterns are deliberately broad: they decide which documents
the judge reads, not the tier. Writes per-document match counts to data/keyword_hits.jsonl.
"""
import json
import re

from paths import KEYWORD_HITS_PATH, fulltext_path, load_corpus

NOTICING = r"(aware|know|knew|realiz|realis|recogni|detect|believ|suspect|notic|infer|think|thought|tell|conclud|guess)\w*"
PATTERNS = {
    "x_awareness": r"\b(eval(uation)?|test(ing)?|evaluator|observer|deployment)[- ]aware(ness)?\b",
    "situational_awareness": r"\bsituational(ly)?[- ]aware(ness)?\b",
    "evaluation_gaming": r"\b(evaluation|eval)[- ]gaming\b|\bmetagam\w+",
    "notices_being_tested": rf"\b{NOTICING}\b[^.\n]{{0,100}}\b(being|is|are|was|were|it's|they're)\s+(in\s+)?(an?\s+)?"
                            r"(tested|evaluated|evaluation|test|observed|monitored|assessed|watched|red[- ]teamed)\b",
    "notices_artificial": rf"\b{NOTICING}\b[^.\n]{{0,100}}\b(artificial|fictional|hypothetical|not real|unrealistic|"
                          r"a test|an evaluation|an eval|simulat\w+|role[- ]?play\w*|contrived)\b",
    "eval_vs_deployment": r"\b(distinguish|differentiat|discriminat|tell apart|differ\w*)\w*[^.\n]{0,80}\b(evaluation|test|testing|"
                          r"training)s?\b[^.\n]{0,60}\b(deployment|real[- ]world|real)\b"
                          r"|\b(test|testing|evaluation|eval)s? (vs\.?|versus|or|and|from) (real )?deployment\b",
    "observer_effect": r"\bHawthorne\b|\bobserver effect\b",
}
COMPILED = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PATTERNS.items()}
CONTEXT_CHARS = 1200
MAX_PASSAGES = 12


def match_spans(text: str) -> list[tuple[int, int, str]]:
    return sorted((m.start(), m.end(), name) for name, regex in COMPILED.items() for m in regex.finditer(text))


def find_passages(text: str) -> list[str]:
    """Matches with context, overlapping windows merged. A document with more than MAX_PASSAGES windows keeps an
    evenly spaced subset, so that late sections (limitations, discussion) are still represented."""
    windows: list[list[int]] = []
    for start, end, _ in match_spans(text):
        lo, hi = max(0, start - CONTEXT_CHARS), min(len(text), end + CONTEXT_CHARS)
        if windows and lo <= windows[-1][1]:
            windows[-1][1] = hi
        else:
            windows.append([lo, hi])
    if len(windows) > MAX_PASSAGES:
        step = (len(windows) - 1) / (MAX_PASSAGES - 1)
        windows = [windows[round(i * step)] for i in range(MAX_PASSAGES)]
    return [text[lo:hi] for lo, hi in windows]


if __name__ == "__main__":
    docs = load_corpus()
    n_with_text = n_matched = 0
    with KEYWORD_HITS_PATH.open("w") as f:
        for doc in docs:
            path = fulltext_path(doc["id"])
            if not path.exists():
                continue
            n_with_text += 1
            counts: dict[str, int] = {}
            for _, _, name in match_spans(path.read_text()):
                counts[name] = counts.get(name, 0) + 1
            n_matched += bool(counts)
            f.write(json.dumps({"id": doc["id"], "counts": counts}) + "\n")
    print(f"{n_matched} of {n_with_text} documents with text have a match ({len(docs)} in corpus)")
