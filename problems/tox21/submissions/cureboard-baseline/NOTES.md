# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and one random forest per toxicity test, trained on the molecules that were tested.

Score when the problem opened: macro AUROC 0.731.

Ideas left for the next person:
- Learn the 12 tests together (multi-task network) rather than 12 separate forests.
- Graph neural networks on the molecule graph.
- Other fingerprints and RDKit descriptors.
