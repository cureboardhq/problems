# Notes

What this does: Baseline: the shape shrunk to 16 x 16 x 16 voxels plus its volume, reduced to 50 components (PCA), then logistic regression. No neural network: room to beat it.

Score when the problem opened: AUROC 0.758 (AUPRC 0.43).

Ideas left for the next person:
- Hand-made shape measures: volume, surface area, thickness of each limb, bounding box.
- A small 3D convolutional network with rotations as augmentation.
- Left and right glands of one patient are in the same set: there is no leak, but they are not independent.
