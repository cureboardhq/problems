# Notes

What this does: Baseline: a gradient-boosted tree model on all the columns as they are built.

Score when the problem opened: AUROC 0.657.

Ideas left for the next person:
- The three previous-visit counts and the discharge code carry most of the signal; start with them alone as a reference.
- The ICD-9 chapters are a coarse grouping of the three diagnosis columns: a finer grouping, or the raw codes as categories, may help.
- Published scores on this file are usually around 0.64 to 0.69 AUROC, with one encounter per patient and the deaths removed, as here. Anything far above that is usually a leak: check you have not used the readmission column.
