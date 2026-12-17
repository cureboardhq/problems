# Notes

What this does: one gradient-boosted tree model on every column, with the missing values left as they
are (the model handles them). No feature engineering, no calibration.

Ideas left for the next person: score age alone first, it is the reference to beat. Deaths are about
one adult in twenty, so cross-validate on folds stratified by the outcome, and look at the precision
in the top few percent of the risk rather than the AUROC alone. The published blood-panel clocks
(PhenoAge and the like) are built from a handful of these columns plus age: rebuilding one here, and
comparing it with a model free to use the whole panel, is the interesting experiment.
