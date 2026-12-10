# Notes

What this does: Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then logistic regression. No neural network: room to beat it.

Score when the problem opened: AUROC 0.922.

Ideas left for the next person:
- A small convolutional network, or a pre-trained one.
- Check calibration: models trained here are often overconfident on this test set.
- Augmentation with small rotations and contrast changes.
