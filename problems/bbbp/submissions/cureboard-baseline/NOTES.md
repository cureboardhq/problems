# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: AUROC 0.806.

Ideas left for the next person:
- RDKit descriptors (molecular weight, polar surface area, logP) next to the fingerprints.
- Graph neural networks.
- Check the label balance: most molecules cross, the score depends on the few that do not.
