"""The README's chart: the eval's means as bars, in an SVG for each color scheme."""

import re

import pytest

from voice_eval.chart import Bar, svg

BARS = [Bar("Cold draft", 11.8), Bar("In the voice", 8.6), Bar("After samples", 13.5)]


def rects(text: str) -> list[dict[str, str]]:
    found = []
    for tag in re.findall(r"<rect [^>]*>", text):
        found.append(dict(re.findall(r'(\w[\w-]*)="([^"]*)"', tag)))
    return [rect for rect in found if rect.get("class") == "bar"]


def test_each_value_is_a_bar_whose_length_follows_the_value() -> None:
    drawn = rects(svg(BARS, title="Edit cost", subtitle="Lower is less to change", mode="light"))
    widths = [float(rect["width"]) for rect in drawn]
    assert len(widths) == 3
    assert widths[2] > widths[0] > widths[1]
    assert widths[0] / widths[2] == pytest.approx(11.8 / 13.5, rel=0.01)


def test_the_longest_bar_fills_the_plot_and_no_bar_is_thicker_than_the_cap() -> None:
    text = svg(BARS, title="t", subtitle="s", mode="light")
    drawn = rects(text)
    assert all(float(rect["height"]) <= 24 for rect in drawn)
    assert max(float(rect["width"]) for rect in drawn) == pytest.approx(
        float(re.search(r'data-plot-width="([\d.]+)"', text).group(1))  # type: ignore[union-attr]
    )


def test_every_bar_is_labelled_with_its_name_and_its_value() -> None:
    text = svg(BARS, title="t", subtitle="s", mode="light")
    for bar in BARS:
        assert f">{bar.label}<" in text
        assert f">{bar.value:.1f}<" in text


def test_the_title_and_the_subtitle_are_drawn() -> None:
    text = svg(BARS, title="Edit cost, mean tokens", subtitle="14 held-out pairs", mode="light")
    assert ">Edit cost, mean tokens<" in text
    assert ">14 held-out pairs<" in text


def test_text_in_a_label_is_escaped() -> None:
    text = svg([Bar("A <b> & c", 1.0)], title="x < y", subtitle="", mode="light")
    assert "A &lt;b&gt; &amp; c" in text
    assert "x &lt; y" in text
    assert "<b>" not in text


def test_each_mode_uses_its_own_inks_and_the_same_marks() -> None:
    light = svg(BARS, title="t", subtitle="s", mode="light")
    dark = svg(BARS, title="t", subtitle="s", mode="dark")
    assert "#191919" in light
    assert "#efefef" not in light
    assert "#efefef" in dark
    assert "#191919" not in dark
    assert rects(light)[0]["width"] == rects(dark)[0]["width"]


def test_an_unknown_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="light or dark"):
        svg(BARS, title="t", subtitle="s", mode="sepia")


def test_a_chart_needs_a_bar_with_a_value_above_zero() -> None:
    with pytest.raises(ValueError, match="nothing to draw"):
        svg([], title="t", subtitle="s", mode="light")
    with pytest.raises(ValueError, match="nothing to draw"):
        svg([Bar("Zero", 0.0)], title="t", subtitle="s", mode="light")


def test_the_svg_stands_alone_with_a_transparent_background() -> None:
    text = svg(BARS, title="t", subtitle="s", mode="light")
    assert text.startswith("<svg ")
    assert 'xmlns="http://www.w3.org/2000/svg"' in text
    assert "<rect" in text
    assert 'fill="#ffffff"' not in text
    assert "<title>" in text


def test_a_value_is_shown_with_one_decimal() -> None:
    text = svg([Bar("A", 3.0), Bar("B", 12.25)], title="t", subtitle="s", mode="light")
    assert ">3.0<" in text
    assert ">12.2<" in text or ">12.3<" in text


def test_a_negative_value_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        svg([Bar("Down", -2.0), Bar("Up", 3.0)], title="t", subtitle="s", mode="light")
