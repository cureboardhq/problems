# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest.

Score when the problem opened: AUROC 0.841.

Ideas left for the next person:
- Only 91 toxic molecules in the training set: class weights and the number of trees matter more than the model family.
- RDKit descriptors (weight, polar surface area, logP, charges) next to the fingerprints.
- The set also carries an FDA_APPROVED column, which prepare.py drops: predicting both at once is a free extra signal.
