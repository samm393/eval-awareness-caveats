"""Judge each document's scope and eval-awareness tier (SPEC.md, "Tiers") with an OpenAI model (JUDGE_MODEL).

Default: the judge reads the title, the opening and the keyword-matched passages (the full text for system cards); appends to data/verdicts.jsonl and
skips documents already judged. With --recall-check N it instead reads the full text of N random documents that had
no keyword match and writes data/recall_check.jsonl, to estimate what the keyword scan misses.

Needs OPENAI_API_KEY in the environment.
"""
import argparse
import asyncio
import json
import random
from pathlib import Path

from openai import AsyncOpenAI

from keyword_scan import find_passages
from paths import DATA_DIR, VERDICTS_PATH, fulltext_path, load_corpus

RECALL_CHECK_PATH = DATA_DIR / "recall_check.jsonl"
OPENING_CHARS = 3000
FULL_TEXT_MAX_CHARS = 600_000
FULL_TEXT_SOURCES = {"system_card"}  # long documents with many keyword matches: a sample of passages misses too much
RECALL_CHECK_SEED = 0
JUDGE_MODEL = "gpt-6-luna"
JUDGE_CONCURRENCY = 200

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["in_scope", "about_eval_awareness", "tier", "measured", "quote", "rationale"],
    "properties": {
        "in_scope": {"type": "boolean"},
        "about_eval_awareness": {"type": "boolean"},
        "tier": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
        "measured": {"type": "boolean"},
        "quote": {"type": "string"},
        "rationale": {"type": "string"},
    },
}

PROMPT = """You are classifying an AI safety paper or blog post for a survey of how the field treats "eval awareness":
the possibility that an AI model recognises (or suspects) that it is being tested or evaluated, or that a scenario is
artificial, and behaves differently than it would in real use.

Document title: {title}
Source: {source}, {date}

Opening of the document:
<opening>
{opening}
</opening>

{body_heading}
<body>
{body}
</body>

Answer these about the document.

in_scope: true if the document reports its OWN empirical results about how LLMs or LLM agents behave (their
propensities, alignment, honesty, deception, sycophancy, power-seeking, rule-following or other safety-relevant
behaviour), obtained in scenarios, prompts or environments that the authors or an evaluator set up. False for purely
conceptual or position pieces, surveys, forecasting, governance, interpretability with no behavioural claim, pure
capability benchmarks (accuracy, coding, maths), jailbreak or adversarial-robustness attacks, and work that is not
about LLMs.

about_eval_awareness: true if eval awareness (or the model telling tests from deployment) is the main subject of the
document, rather than a side consideration for some other result.

tier: the HIGHEST of these that the document reaches. Judge only what the authors say; ignore bibliography entries.
0 = none. Nothing about the model recognising that it is being tested or that the scenario is artificial.
    Mentions of situational awareness or of sandbagging in general, with no link to the model recognising evaluation,
    are 0.
1 = background. Mentions eval awareness as a phenomenon, as a risk for evaluations in general, or in related work,
    but does not apply it to the document's own results.
2 = caveat. Says the document's own results may be affected by it (a limitation or threat to validity), without
    presenting evidence either way.
3 = checked. Looks for eval awareness in its own setup: inspects reasoning for verbalised awareness, asks the model
    whether it thinks it is being tested, uses probes, or compares more and less realistic variants. The authors do
    not conclude that it seriously undermines their results.
4 = undermines. States that eval awareness substantially limits, confounds or may invalidate what can be concluded
    from its own results, or from evaluations of this kind (for example: observed good behaviour cannot be taken as
    evidence of real behaviour because the model may know it is being tested).

measured: true if the document reports any measurement of eval awareness in its own setup (as in tier 3), whatever
the tier.

quote: the single passage (verbatim, at most 60 words) that best supports the tier. Empty string for tier 0.

rationale: one sentence.
"""


def build_prompt(doc: dict, full_text: bool) -> str:
    text = fulltext_path(doc["id"]).read_text()
    if full_text:
        heading, body = "Full text of the document:", text[:FULL_TEXT_MAX_CHARS]
    else:
        passages = find_passages(text)
        heading = ("Passages from the document that matched a broad keyword search for eval awareness "
                   "(many matches are irrelevant):")
        body = "\n\n[...]\n\n".join(passages) if passages else "(No passage matched. Unless the opening says otherwise, the tier is 0.)"
    opening = doc.get("abstract") or text[:OPENING_CHARS]
    return PROMPT.format(title=doc["title"], source=doc["source"], date=doc["date"], opening=opening,
                         body_heading=heading, body=body)


async def judge_all(docs: list[dict], out_path: Path, full_text: bool) -> None:
    client = AsyncOpenAI(max_retries=20)
    slots = asyncio.Semaphore(JUDGE_CONCURRENCY)
    tokens = {"input": 0, "output": 0}

    async def judge_one(doc: dict) -> dict:
        prompt = build_prompt(doc, full_text or doc["source"] in FULL_TEXT_SOURCES)
        async with slots:
            response = await client.chat.completions.create(
                model=JUDGE_MODEL, messages=[{"role": "user", "content": prompt}], reasoning_effort="medium",
                response_format={"type": "json_schema",
                                 "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}})
        tokens["input"] += response.usage.prompt_tokens
        tokens["output"] += response.usage.completion_tokens
        return {"id": doc["id"], **json.loads(response.choices[0].message.content)}

    with out_path.open("a") as f:
        for i, task in enumerate(asyncio.as_completed([judge_one(doc) for doc in docs])):
            f.write(json.dumps(await task) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i + 1}/{len(docs)} judged; tokens so far {tokens}", flush=True)
    print(f"done; {JUDGE_MODEL} tokens: {tokens}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recall-check", type=int, default=0, metavar="N")
    parser.add_argument("--limit", type=int, default=None, help="judge at most this many documents (for a trial run)")
    args = parser.parse_args()

    docs = [d for d in load_corpus() if fulltext_path(d["id"]).exists()]
    if args.recall_check:
        unmatched = [d for d in docs if not find_passages(fulltext_path(d["id"]).read_text())]
        sample = random.Random(RECALL_CHECK_SEED).sample(unmatched, args.recall_check)
        asyncio.run(judge_all(sample, RECALL_CHECK_PATH, full_text=True))
    else:
        done = {json.loads(line)["id"] for line in VERDICTS_PATH.open()} if VERDICTS_PATH.exists() else set()
        todo = [d for d in docs if d["id"] not in done][:args.limit]
        print(f"{len(todo)} documents to judge ({len(done)} already done)", flush=True)
        asyncio.run(judge_all(todo, VERDICTS_PATH, full_text=False))
