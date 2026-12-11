# Notes

What this does: Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then a gradient-boosted tree model. No neural network: room to beat it.

Score when the problem opened: accuracy 0.775 (macro F1 0.77).

Ideas left for the next person:
- A small convolutional network: shapes and textures matter more than a thumbnail shows.
- No left-right flips: left and right organs are separate classes.
- Look at the confusion between pancreas, spleen and kidneys.
