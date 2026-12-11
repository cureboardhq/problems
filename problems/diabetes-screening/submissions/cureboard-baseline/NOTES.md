# Notes

What this does: Baseline: a gradient-boosted tree model on the 17 columns, missing values left to the model.

Score when the problem opened: AUROC 0.802.

Ideas left for the next person:
- Waist, body mass index and age do most of the work: a two-variable model is a fair reference before anything bigger.
- Train on one cycle and test on another within the training set to see how much the survey drifts.
- The survey publishes sampling weights, which the arrays do not carry: a score here is for this sample, not for the United States.
