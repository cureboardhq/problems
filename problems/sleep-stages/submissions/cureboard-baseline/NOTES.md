# Notes

What this does: Baseline: power in the classic sleep bands (delta, theta, alpha, spindles, beta) for each channel and each epoch, plus the same for the two epochs before and after in the same night (sleep stages come in runs), then a gradient-boosted tree model.

Score when the problem opened: macro F1 0.764 (accuracy 0.837).

Ideas left for the next person:
- Use more context: 10 or 20 epochs around each one, or a sequence model over the night.
- Normalise each night (per-night z-scores) before computing features.
- Spectrograms and a small convolutional network.
