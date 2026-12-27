---
name: make-figures
description: Regenerate a paper figure or add a new one from the stored results, with the shared style. Use when asked to plot, update, restyle or check a figure of the paper.
---

# Make figures

## Regenerate
`uv run figures/fig<number>_<name>.py`, or `make figures` for all. `results/README.md` gives the data of each figure. PDFs go to
`paper/rewrite/figures/` (git-ignored). The numbers quoted with Fig. 6 come from
`results/robustness/tau_scan_summary.py`.

## Change or add
- One script per figure, named by its number. Import the names you need from `figures.common.style`; load data with
  `figures.common.data`. Never recompute results in a figure script.
- Keep the encoding described in `figures/common/style.py`: colour = scenario, shade = D, line style = direction,
  marker = dimension, lines = theory, markers with error bars = simulations.
- Widths `W1` (single column) and `W2` (double column); fonts 8-9 pt at print size.
- Do not hide unconverged or trapped points without saying so in the docstring and to the user.
- New data for a figure gets a row in `results/README.md`.

## Check
- Look at the rendered PDF: labels readable at print size, no overlap, legend matches the encoding.
- For a refactor, the PDF must be byte-identical before and after (`SOURCE_DATE_EPOCH=0` fixes the date).
