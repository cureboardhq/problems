# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: AUROC 0.749.

Ideas left for the next person:
- A quarter of an hour of random forest on 33,000 molecules; gradient boosting on the same fingerprints trains faster and usually scores higher.
- Count fingerprints rather than bits, or a larger radius: the active series here are large molecules.
- The screen has three levels in its activity column (confirmed active, moderately active, inactive); prepare.py uses the binary label published with the set, but the third level is in the file if you want a softer target.
