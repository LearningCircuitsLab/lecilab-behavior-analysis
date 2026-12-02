"""
The publication style, for code that called figure_style_guido (now
style.set_style("publication"), see style.py).
"""

from lecilab_behavior_analysis.style import color, publication_rc, set_style


def figure_style_publication(font_size: float = 7, palette: str = "colorblind") -> dict:
    """
    Sets the publication style for every figure made after this (small
    fonts, thin lines, editable text in pdf / svg, colour-blind-safe colours,
    no titles or helper text in the plots of the package).

    Returns the colours of correct ("hit") and incorrect ("miss") trials.
    """
    set_style("publication", palette=palette, rc=publication_rc(font_size))
    return {"hit": color("correct"), "miss": color("incorrect")}


# the old name
figure_style_guido = figure_style_publication
