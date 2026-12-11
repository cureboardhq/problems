# Notes

What this does: Baseline: a gradient-boosted tree model on the 13 columns, which copes with the missing values by itself (the three test hospitals recorded far fewer of them than Cleveland).

Score when the problem opened: AUROC 0.826.

Ideas left for the next person:
- Cross-validate on Cleveland and compare with the 0.826 here: the gap is what the change of hospital costs.
- Three of the thirteen columns are almost empty outside Cleveland (vessels coloured, thalassemia, cholesterol in Switzerland). A model that leans on them travels badly; try fitting without them.
- The test hospitals have a much higher rate of narrowed arteries, so a calibrated probability will be off even when the ranking is good.
