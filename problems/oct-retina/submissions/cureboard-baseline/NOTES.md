# Notes

What this does: Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then a gradient-boosted tree model. No neural network: room to beat it.

Score when the problem opened: accuracy 0.614 (macro F1 0.59). Without class weights it was 0.527.

Ideas left for the next person:
- A small convolutional network: the layers of the retina are lines and bumps, which networks read well.
- The training classes are unbalanced and the test is balanced: weight the classes.
- Flip left-right as augmentation.
