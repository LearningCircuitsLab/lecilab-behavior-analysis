"""
Styles of the plots and figures: how much they show, their colours, and
their matplotlib settings (fonts, lines...).

A Style has three parts:

- detail: what the plots draw.

  - "publication": the data, without titles or helper text (corner labels,
    explanations of the symbols); for papers, where the caption explains.
  - "standard": as in the daily reports (titles, legends, reference lines).
  - "full": also the numbers behind each point (number of trials, fitted
    parameters...), to look into the data.

- palette: the colours, by meaning (correct, incorrect, left, right, each
  stimulus modality, each training stage...), so that the same thing has the
  same colour in every plot. See PALETTES.
- rc: matplotlib settings, applied while a figure of the package is drawn.

Ready-made styles (STYLES):

- "report" (default): standard detail, default palette, the sizes of the
  daily reports.
- "publication": publication detail, colour-blind-safe palette, small fonts
  and thin lines, text kept editable in Illustrator (pdf and svg).
- "full": full detail, default palette, the sizes of the daily reports.

Usage::

    from lecilab_behavior_analysis.style import set_style, use_style

    set_style("publication")  # from now on
    set_style("report", palette="colorblind")  # another palette
    set_style("publication", colors={"correct": "green"})  # change some colours
    with use_style("full"):  # only inside the block
        fig, _ = subject_progress(df)
    fig, _ = session_summary(day, style="publication")  # one figure

The plots read the active style (current_style()): color("correct"),
stage_color(stage), shows("full")...
"""

import contextlib
import re
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Tuple, Union

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.colors import to_hex, to_rgb

DETAILS = ("publication", "standard", "full")

# the stimulus modalities of the task, in order
MODALITIES = ("visual", "auditory-cot", "auditory-local-wn", "multisensory")


@dataclass(frozen=True)
class Palette:
    """
    The colours of a style.

    - colors: a colour per meaning (see DEFAULT_COLORS for the names).
    - modalities: a colour per stimulus modality; the training stages of a
      modality get its colour, lighter for easy and darker for hard.
    - groups: colours of groups without a meaning of their own (sessions,
      mice...), in order.
    - cmaps: colormaps: "sequential" (e.g. trials per day, through training),
      "diverging" (e.g. proportion of left choices) and "intensity" (e.g.
      hours of the day the box is used).
    """

    name: str
    colors: Dict[str, str]
    modalities: Dict[str, str]
    groups: Tuple[str, ...]
    cmaps: Dict[str, str] = field(default_factory=dict)


DEFAULT_COLORS = {
    "correct": "forestgreen",
    "incorrect": "firebrick",
    "left": "tab:blue",
    "right": "tab:orange",
    "repeat": "tab:blue",
    "alternate": "tab:orange",
    # a single series of data (e.g. the points of a psychometric curve) and its fit
    "data": "cornflowerblue",
    "fit": "lightcoral",
    # reference lines (chance, session changes) and neutral data (histograms)
    "reference": "gray",
    "neutral": "gray",
    "text": "black",
    "highlight": "black",
    "water": "black",
    "reaction_time": "tab:orange",
    "time_between_trials": "tab:blue",
    "center_pokes": "tab:green",
    "center_hold": "tab:red",
    "habituation": "#8c8c8c",
    "manual_training": "tab:pink",
    # the two kinds of tones of the cloud of tones
    "low_tones": "tab:blue",
    "high_tones": "tab:red",
}

PALETTES: Dict[str, Palette] = {
    "default": Palette(
        name="default",
        colors=DEFAULT_COLORS,
        modalities={
            "visual": "tab:blue",
            "auditory-cot": "tab:orange",
            "auditory-local-wn": "tab:purple",
            "multisensory": "tab:green",
        },
        groups=tuple(to_hex(c) for c in plt.get_cmap("tab10").colors),
        cmaps={"sequential": "viridis", "diverging": "coolwarm", "intensity": "YlGnBu"},
    ),
    # Okabe & Ito (2008), distinguishable with every common colour blindness
    "colorblind": Palette(
        name="colorblind",
        colors={
            **DEFAULT_COLORS,
            "correct": "#009E73",
            "incorrect": "#D55E00",
            "left": "#0072B2",
            "right": "#E69F00",
            "repeat": "#0072B2",
            "alternate": "#E69F00",
            "data": "#0072B2",
            "fit": "#D55E00",
            "reference": "#999999",
            "neutral": "#999999",
            "reaction_time": "#E69F00",
            "time_between_trials": "#56B4E9",
            "center_pokes": "#009E73",
            "center_hold": "#CC79A7",
            "habituation": "#999999",
            "manual_training": "#F0E442",
            "low_tones": "#0072B2",
            "high_tones": "#D55E00",
        },
        modalities={
            "visual": "#0072B2",
            "auditory-cot": "#E69F00",
            "auditory-local-wn": "#CC79A7",
            "multisensory": "#009E73",
        },
        groups=("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"),
        cmaps={"sequential": "cividis", "diverging": "RdBu_r", "intensity": "cividis"},
    ),
    # for printing in black and white
    "grayscale": Palette(
        name="grayscale",
        colors={
            **{name: "0.35" for name in DEFAULT_COLORS},
            "correct": "0.15",
            "incorrect": "0.6",
            "left": "0.15",
            "right": "0.6",
            "repeat": "0.15",
            "alternate": "0.6",
            "data": "0.2",
            "fit": "0.55",
            "reference": "0.6",
            "neutral": "0.6",
            "text": "black",
            "highlight": "black",
            "water": "black",
            "reaction_time": "0.2",
            "time_between_trials": "0.6",
            "center_pokes": "0.2",
            "center_hold": "0.6",
            "habituation": "0.8",
            "manual_training": "0.45",
            "low_tones": "0.15",
            "high_tones": "0.6",
        },
        modalities={"visual": "0.15", "auditory-cot": "0.45", "auditory-local-wn": "0.6", "multisensory": "0.3"},
        groups=("0.0", "0.35", "0.6", "0.8", "0.2", "0.5", "0.7", "0.9"),
        cmaps={"sequential": "Greys", "diverging": "gray", "intensity": "Greys"},
    ),
}

# the matplotlib settings of the daily reports
REPORT_RC: Dict[str, object] = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.title_fontsize": 7,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def publication_rc(font_size: float = 7) -> dict:
    """
    The matplotlib settings of the publication style (from figure_style_guido):
    small fonts and thin lines, for figures printed at their real size.
    """
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": font_size,
        "figure.titlesize": font_size,
        "axes.titlesize": font_size,
        "axes.labelsize": font_size,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1,
        "lines.markersize": 3,
        "patch.linewidth": 0.5,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.size": 2,
        "ytick.minor.size": 2,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "legend.fontsize": font_size,
        "legend.title_fontsize": font_size,
        "legend.frameon": False,
        # text stays text (editable) in pdf, ps and svg
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.transparent": True,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }


@dataclass(frozen=True)
class Style:
    """How the plots look: detail ("publication", "standard", "full"), palette and matplotlib settings."""

    name: str
    detail: str
    palette: Palette
    rc: Dict[str, object]

    def __post_init__(self):
        if self.detail not in DETAILS:
            raise ValueError(f"detail must be one of {DETAILS}, not {self.detail!r}")


STYLES: Dict[str, Style] = {
    "report": Style("report", "standard", PALETTES["default"], REPORT_RC),
    "publication": Style("publication", "publication", PALETTES["colorblind"], publication_rc()),
    "full": Style("full", "full", PALETTES["default"], REPORT_RC),
}

_current: List[Style] = [STYLES["report"]]


def get_style(
    style: Union[str, Style, None] = None,
    palette: Union[str, Palette, None] = None,
    colors: Optional[Dict[str, str]] = None,
    rc: Optional[dict] = None,
    detail: Optional[str] = None,
) -> Style:
    """
    A style: a ready-made one (a name of STYLES) or the active one (None),
    with another palette (a name of PALETTES, or a Palette), some colours
    changed (colors: names of Palette.colors, of the modalities, or a
    training stage), other matplotlib settings (rc) or another detail.
    """
    base = current_style() if style is None else style
    if isinstance(base, str):
        if base not in STYLES:
            raise ValueError(f"Unknown style {base!r}; the styles are {list(STYLES)}")
        base = STYLES[base]
    if palette is not None:
        if isinstance(palette, str):
            if palette not in PALETTES:
                raise ValueError(f"Unknown palette {palette!r}; the palettes are {list(PALETTES)}")
            palette = PALETTES[palette]
        base = replace(base, palette=palette)
    if colors:
        modalities = {k: v for k, v in colors.items() if k in base.palette.modalities}
        others = {k: v for k, v in colors.items() if k not in modalities}
        base = replace(
            base,
            palette=replace(
                base.palette,
                colors={**base.palette.colors, **others},
                modalities={**base.palette.modalities, **modalities},
            ),
        )
    if rc:
        base = replace(base, rc={**base.rc, **rc})
    if detail is not None:
        base = replace(base, detail=detail)
    return base


def current_style() -> Style:
    """The active style (the plots read it)."""
    return _current[-1]


def set_style(
    style: Union[str, Style, None] = "report",
    palette: Union[str, Palette, None] = None,
    colors: Optional[Dict[str, str]] = None,
    rc: Optional[dict] = None,
    detail: Optional[str] = None,
) -> Style:
    """
    Makes a style the active one (see get_style for the arguments), and
    applies its matplotlib settings to every figure made after this.
    set_style("report") goes back to the default.
    """
    new = get_style(style, palette=palette, colors=colors, rc=rc, detail=detail)
    _current[0] = new
    del _current[1:]
    mpl.rcParams.update(new.rc)
    return new


@contextlib.contextmanager
def use_style(
    style: Union[str, Style, None] = None,
    palette: Union[str, Palette, None] = None,
    colors: Optional[Dict[str, str]] = None,
    rc: Optional[dict] = None,
    detail: Optional[str] = None,
) -> Iterator[Style]:
    """
    The style (see get_style), only inside a with block, with its matplotlib
    settings. With no arguments, the active style.
    """
    new = get_style(style, palette=palette, colors=colors, rc=rc, detail=detail)
    _current.append(new)
    try:
        with plt.rc_context(new.rc):
            yield new
    finally:
        _current.pop()


# ---------------------------------------------------------------------------
# What the plots ask for
# ---------------------------------------------------------------------------
def shows(detail: str) -> bool:
    """
    Whether the active style shows what is meant for this detail: shows("standard")
    is False in publication; shows("full") is only True in full.
    """
    return DETAILS.index(current_style().detail) >= DETAILS.index(detail)


def title(ax, text: str, **kwargs) -> None:
    """Sets the title of ax, except in publication detail (the caption says it)."""
    ax.set_title(text if shows("standard") else "", **kwargs)


def color(name: str) -> str:
    """The colour of a meaning (correct, incorrect, left, right...) in the active style."""
    palette = current_style().palette
    if name in palette.colors:
        return palette.colors[name]
    if name in palette.modalities:
        return palette.modalities[name]
    raise KeyError(f"No colour for {name!r}; the names are {sorted(palette.colors)}")


def modality_color(modality: Optional[str]) -> str:
    """The colour of a stimulus modality (neutral if unknown)."""
    palette = current_style().palette
    return palette.modalities.get(modality or "", palette.colors["neutral"])


def _mix(colour: str, other: str, amount: float) -> str:
    rgb, target = to_rgb(colour), to_rgb(other)
    return to_hex(tuple(c + (t - c) * amount for c, t in zip(rgb, target)))


# easy trials are lighter and hard ones darker, in every plot
DIFFICULTIES = ("easy", "medium", "hard")
DIFFICULTY_SHADES = {"easy": ("white", 0.3), "medium": ("white", 0.0), "hard": ("black", 0.3)}


def difficulty_color(base: str, difficulty: str) -> str:
    """The colour base (of a modality, a mouse...), lighter for easy and darker for hard; other values: base."""
    return _mix(base, *DIFFICULTY_SHADES.get(difficulty, ("white", 0.0)))


STAGE_PATTERN = re.compile(r"^TwoAFC_(?P<modality>.+)_(?P<difficulty>easy|medium|hard)$")


def stage_color(stage: str) -> Optional[str]:
    """
    The colour of a training stage, the same in every figure: its modality's
    colour, lighter for easy and darker for hard (TwoAFC_<modality>_<difficulty>);
    habituation and manual training have their own. A colour given with
    set_style(colors={stage: colour}) wins. None for other stages (see stage_colors).
    """
    palette = current_style().palette
    if stage in palette.colors:
        return palette.colors[stage]
    lower = str(stage).lower()
    if lower.startswith("habituation"):
        return palette.colors["habituation"]
    if lower.startswith("manual"):
        return palette.colors["manual_training"]
    match = STAGE_PATTERN.match(str(stage))
    if match and match["modality"] in palette.modalities:
        base = palette.modalities[match["modality"]]
        if match["difficulty"] == "medium":
            return base
        return difficulty_color(base, match["difficulty"])
    return None


def stage_difficulty_color(stage: str, difficulty: str) -> Optional[str]:
    """
    The colour of the trials of a difficulty in a training stage: the colour
    of the modality of the stage, lighter for easy and darker for hard, so
    that a stage with one difficulty keeps its own colour. The colour of the
    stage if its modality is not known.
    """
    palette = current_style().palette
    match = STAGE_PATTERN.match(str(stage))
    if stage in palette.colors or not match or match["modality"] not in palette.modalities:
        return stage_color(stage)
    return difficulty_color(palette.modalities[match["modality"]], difficulty)


def stage_colors(stages) -> Dict[str, str]:
    """A colour per training stage (stage_color; other stages get the group colours, in order)."""
    result, others = {}, iter(group_colors(len(list(stages)) + 1))
    for stage in stages:
        result[stage] = stage_color(stage) or next(others)
    return result


def group_colors(n: int, ordered: bool = False) -> List[str]:
    """
    n colours for groups without a meaning (sessions, mice...): the group
    colours of the palette, or, if there are more groups than colours (or
    ordered, e.g. days), the sequential colormap from start to end.
    """
    palette = current_style().palette
    if not ordered and n <= len(palette.groups):
        return list(palette.groups[:n])
    cmap = plt.get_cmap(palette.cmaps.get("sequential", "viridis"))
    return [to_hex(cmap(i / max(n - 1, 1))) for i in range(n)]


def cmap(kind: str = "sequential") -> str:
    """The name of a colormap of the active palette: "sequential", "diverging" or "intensity"."""
    return current_style().palette.cmaps.get(kind, {"diverging": "coolwarm"}.get(kind, "viridis"))
