# Notes

What this does: Baseline: colour histograms and a 16 x 16 thumbnail, then a gradient-boosted tree regression on the grade (it is ordered), turned back into one score per grade. No neural network: room to beat it.

Score when the problem opened: kappa 0.522 (accuracy 0.48).

Ideas left for the next person:
- A network pre-trained on everyday images (ResNet, EfficientNet), fine-tuned.
- Treat grades as ordered: regression or ordinal losses suit the kappa.
- Augmentation: flips, rotations, light changes.
