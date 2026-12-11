# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: AUROC 0.894.

Ideas left for the next person:
- The published descriptors are dropped on purpose, so computing your own (RDKit, counts, pharmacophores) is the first open avenue.
- The scaffold split puts whole chemical series on one side: look at which series the model gets wrong rather than at the average.
- pIC50 is in the file as a continuous value; prepare.py keeps the published binary label, but a regression trained on pIC50 and thresholded afterwards often ranks better.
