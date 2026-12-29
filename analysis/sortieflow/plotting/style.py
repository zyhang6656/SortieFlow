"""Shared Matplotlib settings for the English paper figures."""

from matplotlib import font_manager, rcParams

FONT = "Times New Roman"


def apply_style():
    for style, weight in (
        ("normal", "normal"),
        ("italic", "normal"),
        ("normal", "bold"),
        ("italic", "bold"),
    ):
        prop = font_manager.FontProperties(family=FONT, style=style, weight=weight)
        font_manager.findfont(prop, fallback_to_default=False)
    rcParams.update(
        {
            "font.family": FONT,
            "text.usetex": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": FONT,
            "mathtext.it": FONT + ":italic",
            "mathtext.bf": FONT + ":bold",
            "mathtext.bfit": FONT + ":italic:bold",
            "mathtext.cal": FONT + ":italic",
            "mathtext.sf": FONT,
            "mathtext.tt": FONT,
            "mathtext.fallback": None,
            "pdf.fonttype": 42,
            "pdf.use14corefonts": False,
            "axes.linewidth": 0.65,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


COLORS = ["#b33226", "#395e91", "#b17028", "#8d5682"]
