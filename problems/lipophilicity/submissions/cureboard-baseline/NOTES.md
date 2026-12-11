# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: RMSE 1.008 logD.

Ideas left for the next person:
- RDKit's Crippen logP takes a millisecond per molecule and is a strong single feature: start there and see what the fingerprints add.
- Gradient boosting on fingerprints plus descriptors is the usual next step.
- Scaffold cross-validation on the training set, not random: a random split flatters every model here.
