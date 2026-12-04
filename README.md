# eval-awareness-caveats

How often does AI safety work say its results may be affected by the model
recognising that it is being evaluated? This repo lists arXiv papers,
LessWrong posts and lab system cards from 2022 to late 2026, has an LLM
judge sort each into one of five tiers, and plots the trend.

![Tier shares by half-year](figures/tier_steps.png)

![System cards by half-year](figures/card_steps.png)

## Tiers

Each document gets the highest tier it reaches.

| Tier | Name | What the document says |
|---|---|---|
| 0 | No mention | Nothing about the model recognising evaluation. |
| 1 | Background mention | Mentions eval awareness as a phenomenon or in related work, but does not apply it to its own results. |
| 2 | Caveat on own results | Says its own results may be affected, without evidence either way. |
| 3 | Checked for it | Looks for it in its own setup: reads reasoning for verbalised awareness, asks the model, probes, or compares realistic and unrealistic variants. |
| 4 | Says it undermines results | Says eval awareness substantially limits or may invalidate what can be concluded. |

## Corpus

- **arXiv:** 2,923 papers from 2022 on whose abstract names language models
  or AI agents and a behavioural-safety topic (scheming, sandbagging,
  sycophancy, reward hacking, …; the list is in `scripts/build_corpus.py`).
  Jailbreak and adversarial-robustness work is left out.
- **LessWrong:** 7,690 posts from 2022 on with the "AI" tag and karma ≥ 20.
- **System cards:** 77 system and model cards for language models from
  Anthropic, OpenAI and Google DeepMind, listed from each lab's index page.

The listings are loose on purpose. The judge also marks whether each
document is *in scope*: it reports its own empirical results about how LLMs
behave in scenarios the authors built. Only in-scope papers and posts enter
the shares (1,540 papers, 819 posts), and those whose main subject is eval
awareness itself are left out. Every system card is counted.

## Method

1. `build_corpus.py` and `build_system_cards.py` list the corpus;
   `fetch_text.py` fetches arXiv full text.
2. `keyword_scan.py` finds passages matching a broad regex for eval
   awareness. These only decide what the judge reads.
3. `judge.py` has GPT-6 Luna read the title, the abstract or opening, and up
   to 12 matched passages with context, and return scope, tier and a
   supporting quote. System cards are judged on their full text.
4. `plot.py` draws the figures.

## Limits

- One LLM judge and no second rater. Reading a sample of quotes showed the
  lines between tiers 2, 3 and 4 are fuzzy, and a few calls are wrong.
  "Any mention" and "tier 2 or above" are safer to read than single tiers.
- The scope call is the judge's.
- Keyword recall was checked on 60 unmatched documents judged on full text:
  one came back above tier 0, and it was a false positive
  (`data/recall_check.jsonl`).
- Anthropic's index dates cards by month (set to the 1st). Google's dates
  come from each card's text and may be last-updated dates. Google's cards
  are short summaries, which may be why they rarely mention the topic.
- The last half-year (2026 H2) runs to late November 2026.

## Run

```bash
uv sync
cd scripts
uv run python build_corpus.py          # data/corpus_arxiv.jsonl, data/corpus_lesswrong.jsonl
uv run python build_system_cards.py    # data/corpus_system_card.jsonl
uv run python fetch_text.py            # data/fulltext/ (not in git)
uv run python keyword_scan.py          # data/keyword_hits.jsonl
OPENAI_API_KEY=... uv run python judge.py   # data/verdicts.jsonl; skips documents already judged
uv run python plot.py tier_steps       # also: card_steps, tiers, system_cards, keywords
```

The corpus listings, keyword counts and judge verdicts are in `data/`, so
the figures can be redrawn without fetching or judging anything. Full texts
are not included. arXiv's listing API throttles heavily; the listing caches
its pages, so rerun `build_corpus.py` to resume.

`scripts/paper_style.py` (figure sizes, fonts and save checks) is vendored
from [ArcadiaImpact/science-of-midtraining](https://github.com/ArcadiaImpact/science-of-midtraining).
