# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: RMSE 1.719 log mol/L.

Ideas left for the next person:
- The four descriptors of the original paper (weight, rotatable bonds, rings, polar surface area) reach about 1.0 on a random split; compute them with RDKit and compare on this scaffold split.
- The target spans 13 log units and the extremes are rare: a loss that is not squared error may rank better.
- Solubility depends on the solid state, which the structure does not say: part of the error is a floor, not a modelling failure.
