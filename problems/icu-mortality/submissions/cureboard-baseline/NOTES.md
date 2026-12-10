# Notes

What this does: Baseline: summarise each variable over the 48 hours (last, first, min, max, mean, how often measured), then a gradient-boosted tree model, which copes with the missing values by itself.

Score when the problem opened: AUROC 0.880.

Ideas left for the next person:
- How often a variable was measured is a signal of its own: add counts per hour.
- Trends: slope over the last 12 hours, worst value in the last 6.
- A recurrent network or a transformer on the hourly grid.
