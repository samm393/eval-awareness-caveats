"""Figures: share of documents per half-year that reach each eval-awareness tier.

    python plot.py keywords   # no judge needed: share of all documents with an explicit eval-awareness phrase
    python plot.py tiers      # share of in-scope documents at each judged tier
    python plot.py system_cards   # each lab system card at its date and tier
    python plot.py tier_steps     # headline version of tiers: stacked steps with intervals
    python plot.py card_steps     # system cards as stacked steps, all labs and per lab

paper_style.py (sizes, fonts, save checks) is vendored from ArcadiaImpact/science-of-midtraining; palette.py holds
the colours.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.ticker
import numpy as np
import pandas as pd

import palette as arc
import paper_style as ps
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from paths import FIGURES_DIR, KEYWORD_HITS_PATH, VERDICTS_PATH, load_corpus

# Patterns that name eval awareness itself, as opposed to the broad ones that only route documents to the judge.
EXPLICIT_PATTERNS = ["x_awareness", "evaluation_gaming", "notices_being_tested", "eval_vs_deployment"]
TIER_NAMES = {1: "Background mention", 2: "Caveat on own results", 3: "Checked for it", 4: "Says it undermines results"}
TIER_COLOURS = {tier: arc.FOREST_LIGHT_STOPS[stop] for tier, stop in {1: 8, 2: 6, 3: 3, 4: 0}.items()}
SOURCE_TITLES = {"arxiv": "arXiv papers", "lesswrong": "LessWrong posts"}
WILSON_Z_90 = 1.645
STEP_CHART_Y_MAX = 45  # percent; the tallest stack is under 40
HEADLINE_PT = 13
HEADLINE_X = 0.02  # figure fraction
NO_MENTION_COLOUR = arc.FAINT_NEUTRAL
CARD_LAB_OFFSET = 0.22  # vertical gap between labs within one tier band, in tier units
MIN_DOCS_PER_PERIOD = 10  # periods with fewer documents are left blank


def load(path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(line) for line in path.open()])


def half_year(date: pd.Series) -> pd.Series:
    return date.str[:4] + date.str[5:7].astype(int).map(lambda month: " H1" if month <= 6 else " H2")


def draw_panels(docs: pd.DataFrame, level_columns: dict[str, str], colours: dict[str, str], stem: str) -> None:
    """One stacked-bar panel per source: for each half-year, the share of documents in each boolean column, with the
    number of documents under each bar's period label. The sources are not pooled: arXiv's volume grows so much
    faster that a pooled share would mostly track the changing mix."""
    docs = docs.assign(period=half_year(docs["date"]))
    periods = sorted(docs["period"].unique())
    with matplotlib.rc_context(arc.rc()):
        fig, axes = ps.figure(4.6, len(SOURCE_TITLES), 1, dpi=72, sharey=True)
        arc.background(fig)
        for ax, (source, title) in zip(axes, SOURCE_TITLES.items()):
            subset = docs[docs["source"] == source]
            counts = subset.groupby("period").size().reindex(periods, fill_value=0)
            shares = 100 * subset.groupby("period")[list(level_columns)].mean().reindex(periods)
            shares = shares.where(counts >= MIN_DOCS_PER_PERIOD, 0.0)
            bottom = pd.Series(0.0, index=shares.index)
            for column, label in level_columns.items():
                ax.bar(shares.index, shares[column], bottom=bottom, color=colours[column], label=label, width=0.75)
                bottom += shares[column]
            ax.set_xticks(range(len(shares)), [f"{period[2:]}\nn={counts[period]}" for period in shares.index])
            ax.set_title(title)
            ax.set_ylabel("Share of documents (%)")
        for ax in axes:  # after every panel is drawn: the y axis is shared and the grid follows its final ticks
            arc.grid(ax)
        handles, labels = axes[0].get_legend_handles_labels()
        axes[0].legend(handles[::-1], labels[::-1], loc="upper left")
        ps.save(fig, FIGURES_DIR, stem, formats=("pdf", "png", "svg"), paint_keywords=False)


def plot_keywords() -> None:
    hits = load(KEYWORD_HITS_PATH)
    hits["explicit"] = hits["counts"].map(lambda counts: any(name in counts for name in EXPLICIT_PATTERNS))
    docs = pd.DataFrame(load_corpus()).merge(hits, on="id")
    draw_panels(docs, {"explicit": "Has an explicit eval-awareness phrase"}, {"explicit": arc.text_colour()},
                "keyword_share")


def plot_tiers() -> None:
    docs = pd.DataFrame(load_corpus()).merge(load(VERDICTS_PATH), on="id")
    docs = docs[docs["in_scope"] & ~docs["about_eval_awareness"]]
    columns = {}
    for tier, name in TIER_NAMES.items():
        docs[f"tier_{tier}"] = docs["tier"] == tier
        columns[f"tier_{tier}"] = name
    draw_panels(docs, columns, {f"tier_{tier}": colour for tier, colour in TIER_COLOURS.items()}, "tier_share")


def wilson_interval(successes: int, n: int) -> tuple[float, float]:
    centre = (successes + WILSON_Z_90 ** 2 / 2) / (n + WILSON_Z_90 ** 2)
    half = WILSON_Z_90 * np.sqrt(successes * (n - successes) / n + WILSON_Z_90 ** 2 / 4) / (n + WILSON_Z_90 ** 2)
    return 100 * (centre - half), 100 * (centre + half)


def draw_step_panel(ax, subset: pd.DataFrame, periods: list[str], as_share: bool,
                    no_mention_layer: bool = False) -> None:
    """Stacked step areas per half-year with the strongest tier at the bottom, and a marked point on the documents
    at tier 2 or above (caveat, check or question their own results). As shares, the point carries a 90% interval
    and half-years with too few documents are blank; as counts, every half-year is drawn. `no_mention_layer` tops
    the stack with the documents that say nothing, so that a count stack's height is the number of documents."""
    edges = np.arange(len(periods) + 1)
    counts = subset.groupby("period").size().reindex(periods, fill_value=0)
    drawn = counts >= MIN_DOCS_PER_PERIOD if as_share else counts >= 0
    scale = 100 / counts.where(drawn) if as_share else pd.Series(1.0, index=periods)
    bottom = np.zeros(len(periods))
    for tier in sorted(TIER_NAMES, reverse=True) + [0] * no_mention_layer:
        of_tier = subset[subset["tier"] == tier].groupby("period").size().reindex(periods, fill_value=0)
        top = bottom + (of_tier * scale).to_numpy()
        ax.fill_between(edges, np.append(bottom, bottom[-1]), np.append(top, top[-1]), step="post",
                        color=TIER_COLOURS.get(tier, NO_MENTION_COLOUR), linewidth=0)
        ax.step(edges, np.append(top, top[-1]), where="post", color=arc.background_colour(), linewidth=0.8)
        bottom = top
    caveat_or_above = subset[subset["tier"] >= 2].groupby("period").size().reindex(periods, fill_value=0)
    for index, period in enumerate(periods):
        if not drawn[period]:
            continue
        value = caveat_or_above[period] * scale[period]
        label_at = value
        if as_share:
            low, label_at = wilson_interval(caveat_or_above[period], counts[period])
            ax.plot([index + 0.5] * 2, [low, label_at], color=arc.CRIMSON, linewidth=1.2, zorder=3)
        ax.plot(index + 0.5, value, "o", color=arc.CRIMSON, markersize=4, zorder=4)
        ax.annotate(f"{value:.0f}%" if as_share else f"{value:.0f}", (index + 0.5, label_at), xytext=(0, 4),
                    textcoords="offset points", ha="center", color=arc.CRIMSON, fontweight="bold")
    ax.set_xticks(edges[:-1] + 0.5, [f"{period[2:]}\nn={counts[period]}" for period in periods])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(0, len(periods))
    if as_share:
        ax.set_ylim(0, STEP_CHART_Y_MAX)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    else:
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=5))
    arc.grid(ax)


def draw_tier_legend(fig, top: float, marker_label: str, no_mention: bool) -> None:
    handles = [Patch(color=NO_MENTION_COLOUR, label="No mention")] * no_mention
    handles += [Patch(color=TIER_COLOURS[tier], label=TIER_NAMES[tier]) for tier in sorted(TIER_NAMES)]
    handles.append(Line2D([], [], color=arc.CRIMSON, marker="o", markersize=4, linewidth=1.2, label=marker_label))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(HEADLINE_X - 0.01, top), ncols=2,
               columnspacing=1.5, handlelength=1.2)


def plot_tier_steps() -> None:
    """A headline version of the tier shares, with LessWrong also shown as numbers of posts. Whatever is not in a
    stack (the white space above it, for shares) says nothing about eval awareness."""
    docs = pd.DataFrame(load_corpus()).merge(load(VERDICTS_PATH), on="id")
    docs = docs[docs["in_scope"] & ~docs["about_eval_awareness"]]
    docs = docs.assign(period=half_year(docs["date"]))
    periods = sorted(docs["period"].unique())
    arxiv, lesswrong = (docs[docs["source"] == source] for source in ("arxiv", "lesswrong"))

    def latest_share(subset: pd.DataFrame) -> float:
        latest = subset[subset["period"] == periods[-1]]
        return 100 * (latest["tier"] >= 2).mean()

    with matplotlib.rc_context(arc.rc()):
        fig, (ax_arxiv, ax_lw_share, ax_lw_count) = ps.figure(8.4, 3, 1, dpi=72)
        arc.background(fig)
        ps.reserve_band(fig, top_in=1.3, bottom_in=0.42)
        draw_step_panel(ax_arxiv, arxiv, periods, as_share=True)
        ax_arxiv.set_title(f"arXiv papers: {latest_share(arxiv):.0f}% now caveat or check their own results", loc="left")
        draw_step_panel(ax_lw_share, lesswrong, periods, as_share=True)
        ax_lw_share.set_title(f"LessWrong posts: {latest_share(lesswrong):.0f}% now caveat or check their own results",
                              loc="left")
        draw_step_panel(ax_lw_count, lesswrong, periods, as_share=False)
        ax_lw_count.set_title("LessWrong posts: number that mention eval awareness", loc="left")
        ax_lw_count.set_ylabel("Posts")
        fig.text(HEADLINE_X, 0.988, "Eval-awareness caveats are rising in AI safety work", va="top",
                 fontsize=HEADLINE_PT, fontweight="bold")
        fig.text(HEADLINE_X, 0.953, "Empirical papers and posts by the strongest thing they say, per half-year",
                 va="top", fontsize=ps.LABEL_PT)
        draw_tier_legend(fig, 0.93, "Caveat or stronger (share: 90% interval)", no_mention=False)
        fig.text(HEADLINE_X, 0.008, "Documents outside a stack say nothing about eval awareness. n: in-scope "
                 "documents.\nShares are left blank below 10 documents. 2026 H2 runs to late November.", va="bottom")
        ps.save(fig, FIGURES_DIR, "tier_steps", formats=("pdf", "png", "svg"), paint_keywords=False)


def plot_card_steps() -> None:
    """System cards as numbers of cards per half-year at each tier, for all three labs together and for each lab.
    Every card is counted, in scope or not, and each stack's height is the number of cards published."""
    docs = pd.DataFrame(load_corpus()).merge(load(VERDICTS_PATH), on="id")
    cards = docs[docs["source"] == "system_card"]
    cards = cards.assign(period=half_year(cards["date"]))
    periods = sorted(cards["period"].unique())
    labs = sorted(cards["lab"].unique())
    with matplotlib.rc_context(arc.rc()):
        fig, axes = ps.figure(9.6, 1 + len(labs), 1, dpi=72)
        arc.background(fig)
        ps.reserve_band(fig, top_in=1.3, bottom_in=0.42)
        for ax, lab in zip(axes, [None] + labs):
            draw_step_panel(ax, cards if lab is None else cards[cards["lab"] == lab], periods, as_share=False,
                            no_mention_layer=True)
            ax.set_title("All three labs" if lab is None else lab, loc="left")
            ax.set_ylabel("Cards")
        fig.text(HEADLINE_X, 0.99, "System cards now check for eval awareness", va="top",
                 fontsize=HEADLINE_PT, fontweight="bold")
        fig.text(HEADLINE_X, 0.96, "System and model cards by the strongest thing they say, per half-year",
                 va="top", fontsize=ps.LABEL_PT)
        draw_tier_legend(fig, 0.94, "Cards with a caveat or stronger", no_mention=True)
        fig.text(HEADLINE_X, 0.008, "Includes addenda and product-specific cards. n: cards published.\n"
                 "2026 H2 runs to late November.", va="bottom")
        ps.save(fig, FIGURES_DIR, "card_steps", formats=("pdf", "png", "svg"), paint_keywords=False)


def plot_system_cards() -> None:
    """One marker per system card at its publication date and judged tier, coloured by lab. Cards sharing a tier are
    spread vertically within the tier's band so that markers do not hide each other."""
    docs = pd.DataFrame(load_corpus()).merge(load(VERDICTS_PATH), on="id")
    cards = docs[docs["source"] == "system_card"].assign(when=lambda d: pd.to_datetime(d["date"])).sort_values("when")
    labs = sorted(cards["lab"].unique())
    with matplotlib.rc_context(arc.rc()):
        fig, ax = ps.figure(3.4, dpi=72)
        arc.background(fig)
        for lab_index, (lab, colour) in enumerate(zip(labs, arc.series(len(labs)))):
            of_lab = cards[cards["lab"] == lab]
            offset = CARD_LAB_OFFSET * (lab_index - (len(labs) - 1) / 2)
            ax.scatter(of_lab["when"], of_lab["tier"] + offset, s=22, color=colour, linewidth=0, label=lab, zorder=3)
        ax.set_yticks(range(5), ["No mention"] + list(TIER_NAMES.values()))
        ax.set_ylim(-0.5, 4.5)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Publication date")
        arc.grid(ax)
        ax.legend(loc="upper left")
        ps.save(fig, FIGURES_DIR, "system_cards", formats=("pdf", "png", "svg"), paint_keywords=False)


if __name__ == "__main__":
    {"keywords": plot_keywords, "tiers": plot_tiers, "system_cards": plot_system_cards, "tier_steps": plot_tier_steps, "card_steps": plot_card_steps}[sys.argv[1]]()
