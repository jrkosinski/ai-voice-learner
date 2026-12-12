# 0024: The README's Chart Is Drawn by a Script From a Run's Trials, and Its Example Is One Live Draw

Decided 2026-12-12. Charting the past-edits run now and PRELUDE later, drawing the chart with a
script in the repo rather than Braintrust, and running the example on a neutral work note were
the owner's choices.

## Decision

- `eval/chart.py` reads a past-edits run's `trials.jsonl`, takes each arm's mean over the pairs
  every arm finished, and writes `docs/past-edits-light.svg` and `docs/past-edits-dark.svg`; the
  README shows them with a `<picture>` that picks by color scheme. `voice_eval.chart` draws the
  SVG from a list of bars and is tested offline
- The chart follows the house data-viz method: a horizontal bar for each arm, one hue since the
  three are one series, bars 20px thick with a 4px rounded data end and a square baseline end,
  every bar labelled with its name and value in the text inks, a hairline baseline, no legend and
  no gridlines, a transparent background
- `eval/draft_example.py` drafts one request cold, the model's answer with an empty system prompt
  and the package's closing line, and in a voice through `draft_into`; `voice_eval.example` holds the
  logic and the Markdown. The README quotes both drafts as they came, and `docs/example.md` keeps
  them with the request and the models
- The evals' backends, a model by name and a voice's model from its settings, live in
  `voice_eval.backends`
- Braintrust is decided against for the chart and the run history

## Why

- A script in the repo draws the chart from the same trials the numbers come from; the SVG is a
  committed file anyone can regenerate, and the README depends on no service and no account
- Two SVGs and a `<picture>` are how GitHub shows a chart that reads on a light and a dark page;
  a single image with one set of inks fails one of them
- The chart holds the means and the count and nothing from the trials, which quote the owner's
  writing
- The first request tried, a plain note that a release slips, came back nearly the same cold and
  in the voice: the cold draft already kept the rules. The example that shows the voice is a
  request with room in it, a short proposal, and the README says so

## Consequences

- The chart has to be redrawn by hand when a run worth showing lands; the item that would
  schedule the eval (pc-brz.3) is where that gets automatic
- The example is one draw of a model that sets no temperature; another draw reads differently
- The chart shows the past-edits run alone until PRELUDE's learning run is paid for
