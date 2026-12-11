# Notes

What this does: Baseline: power in the classic sleep bands (delta, theta, alpha, spindles, beta) for each channel and each epoch, plus the same for the two epochs before and after in the same night (sleep stages come in runs), then a gradient-boosted tree model.

Score when the problem opened: macro F1 0.730 (accuracy 0.780).

Ideas left for the next person:
- Per-night normalisation of the band powers.
- A sequence model over the whole night.
- Compare the placebo and temazepam nights: which stages does the pill make harder to score?
