# Notes

What this does: Baseline: the CT cube shrunk to 16 x 16 x 16 voxels, reduced to 50 components (PCA), then logistic regression over the three types. No neural network: room to beat it.

Score when the problem opened: accuracy 0.488 (macro F1 0.39, kappa 0.16).

Ideas left for the next person:
- A small 3D network at full 64-voxel resolution: the paper only used 28 voxels.
- Rotations and flips in 3D as augmentation: the type does not depend on orientation.
- The fracture is at the centre of the cube: crop tighter.
