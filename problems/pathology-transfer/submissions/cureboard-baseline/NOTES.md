# Notes

What this does: Baseline: colour histograms (stain colours separate tissues well), a 16 x 16 thumbnail, simple texture numbers, then a gradient-boosted tree model. No neural network: room to beat it.

Score when the problem opened: accuracy 0.844 (macro F1 0.80).

Ideas left for the next person:
- A small convolutional network: tiles are textures, networks read them well.
- Stain augmentation (colour jitter in HED space) to cope with slides gathered apart.
- Compare cross-validation on the training tiles with the test score: the gap is the cost of new patients.
