# Notes

What this does: Baseline: a 32 x 32 thumbnail, reduced to 50 components (PCA), then logistic regression. No neural network: room to beat it.

Score when the problem opened: AUROC 0.807.

Ideas left for the next person:
- A pre-trained network with strong augmentation: 624 images is little.
- Cross-validation with several seeds: on 156 test images, scores move a lot.
- Crop around the lesion before classifying.
