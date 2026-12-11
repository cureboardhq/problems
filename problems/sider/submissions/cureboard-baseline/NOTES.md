# Notes

What this does: Baseline: Morgan fingerprints (radius 2, 2048 bits) and a random forest per organ system.

Score when the problem opened: macro AUROC 0.591.

Ideas left for the next person:
- The 26 systems are correlated: one multi-task model beats 26 independent forests on this set.
- Most systems are mentioned for more than half the drugs, so AUROC is driven by the few drugs with short labels: look at the per-system numbers before tuning.
- The labels are what the label says, not what the drug causes. A molecule marketed for thirty years has a longer list than a recent one, which is a bias a model can learn instead of chemistry.
