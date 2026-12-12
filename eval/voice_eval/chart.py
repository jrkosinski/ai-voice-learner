"""The README's chart: a few means as horizontal bars, one SVG for each color scheme.

One series, so one hue for every bar, and no legend: the title says what's plotted. Each bar is
labelled with its name and its value, which is the whole point of a chart of three numbers; there
are no gridlines to carry what the labels already say. The marks follow the house data-viz specs:
bars no thicker than 24px, a 4px rounded data end and a square baseline end, text in the text
inks and never in the series color, a hairline baseline one step off the surface. The background
is transparent, and `mode` picks the inks and the hue step for a light or a dark page; a README
shows the two with a `<picture>` element.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from xml.sax.saxutils import escape

INKS = {
    "light": {"text": "#191919", "muted": "#666666", "bar": "#257de0", "line": "#e0e0e0"},
    "dark": {"text": "#efefef", "muted": "#9c9c9c", "bar": "#338ced", "line": "#383838"},
}
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH = 640
LABELS = 128
VALUES = 56
PADDING = 20
ROW = 40
BAR = 20
RADIUS = 4
TITLE_HEIGHT = 56


@dataclass(frozen=True, slots=True)
class Bar:
    """One bar: its name and its value."""

    label: str
    value: float


def svg(bars: Sequence[Bar], *, title: str, subtitle: str, mode: str) -> str:
    """The bars as an SVG document, longest bar filling the plot."""
    if mode not in INKS:
        raise ValueError("mode must be light or dark")
    if any(bar.value < 0 for bar in bars):
        raise ValueError("a bar can't be negative")
    longest = max((bar.value for bar in bars), default=0.0)
    if longest <= 0:
        raise ValueError("nothing to draw: no bar has a value above zero")
    ink = INKS[mode]
    plot = WIDTH - PADDING - LABELS - VALUES - PADDING
    left = PADDING + LABELS
    top = TITLE_HEIGHT if subtitle else TITLE_HEIGHT - 16
    height = top + ROW * len(bars) + PADDING
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
        f'viewBox="0 0 {WIDTH} {height}" role="img" data-plot-width="{plot}" '
        f'font-family="{FONT}">',
        f"<title>{escape(title)}</title>",
        f'<text x="{PADDING}" y="{PADDING + 4}" font-size="16" font-weight="600" '
        f'fill="{ink["text"]}">{escape(title)}</text>',
    ]
    if subtitle:
        parts.append(
            f'<text x="{PADDING}" y="{PADDING + 24}" font-size="12" fill="{ink["muted"]}">'
            f"{escape(subtitle)}</text>"
        )
    for index, bar in enumerate(bars):
        y = top + ROW * index
        width = plot * bar.value / longest
        middle = y + BAR / 2
        parts += [
            f'<text x="{left - 12}" y="{middle}" font-size="13" text-anchor="end" '
            f'dominant-baseline="central" fill="{ink["text"]}">{escape(bar.label)}</text>',
            f'<rect class="bar" x="{left}" y="{y}" width="{width:.1f}" height="{BAR}" '
            f'rx="{RADIUS}" fill="{ink["bar"]}"/>',
        ]
        if width > RADIUS:
            # The data end stays rounded; the baseline end is squared off.
            parts.append(
                f'<rect class="bar-end" x="{left}" y="{y}" width="{RADIUS}" height="{BAR}" '
                f'fill="{ink["bar"]}"/>'
            )
        parts.append(
            f'<text x="{left + width + 8:.1f}" y="{middle}" font-size="13" font-weight="600" '
            f'dominant-baseline="central" fill="{ink["text"]}">{bar.value:.1f}</text>'
        )
    bottom = top + ROW * len(bars) - (ROW - BAR)
    parts.append(
        f'<line x1="{left}" y1="{top - 8}" x2="{left}" y2="{bottom + 8}" '
        f'stroke="{ink["line"]}" stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
