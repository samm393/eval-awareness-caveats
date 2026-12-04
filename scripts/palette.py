"""Colours and small matplotlib helpers for the figures, on top of paper_style."""
import matplotlib
from matplotlib.patches import Rectangle

import paper_style as ps

TEXT_COLOUR = "#24332C"
BACKGROUND_COLOUR = "#FFFFFF"
CRIMSON, SKY, FERN = "#AC2F31", "#5B90C8", "#6FA572"
# Sequential greens, dark to light.
FOREST_LIGHT_STOPS = ["#24332C", "#33493A", "#425F48", "#55765C", "#688D71", "#7EA487", "#95BC9E", "#B5D1BD", "#D4E7DA"]
FAINT_NEUTRAL = "#DADDDC"  # the text colour blended 85% of the way to the background
GRID_ALPHA = 0.15


def text_colour() -> str:
    return TEXT_COLOUR


def background_colour() -> str:
    return BACKGROUND_COLOUR


def series(n: int) -> list[str]:
    return [CRIMSON, SKY, FERN][:n]


def rc() -> dict:
    """paper_style's rc with text, axes and ticks in the text colour, no rc grid, and the axis drawn above bars."""
    base = ps.rc()
    base.update({"text.color": TEXT_COLOUR, "axes.labelcolor": TEXT_COLOUR, "axes.titlecolor": TEXT_COLOUR,
                 "axes.edgecolor": TEXT_COLOUR, "xtick.color": TEXT_COLOUR, "ytick.color": TEXT_COLOUR,
                 "xtick.labelcolor": TEXT_COLOUR, "ytick.labelcolor": TEXT_COLOUR, "legend.labelcolor": TEXT_COLOUR,
                 "axes.grid": False, "grid.color": TEXT_COLOUR, "axes.axisbelow": False, "patch.edgecolor": "none"})
    return base


def background(fig) -> None:
    """paper_style.save writes a transparent canvas, so the white background is a figure-spanning rectangle."""
    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure, facecolor=BACKGROUND_COLOUR, edgecolor="none",
                             zorder=-10))


def grid(ax) -> None:
    """Horizontal grid lines at the current major ticks, behind the data. Call after the limits are set."""
    low, high = sorted(ax.get_ylim())
    for y in ax.get_yticks():
        if low <= y <= high:
            ax.axhline(y, color=matplotlib.rcParams["grid.color"], alpha=GRID_ALPHA, linewidth=0.6, zorder=0.5)
