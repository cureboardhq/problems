# Notes

What this does: Baseline: find the heartbeats in each minute, describe the heart rate and how it swings (apnea makes the heart slow down and speed up in cycles of 30 to 90 seconds) and how the height of the beats changes with breathing, add the same numbers for the two minutes before and after, then a gradient-boosted tree model.

Score when the problem opened: AUROC 0.936 (AUPRC 0.910).

Ideas left for the next person:
- Use a longer context: 5 to 10 minutes on each side, or a sequence model over the night.
- ECG-derived respiration: the beat axis and amplitude follow breathing; estimate the breathing signal and its pauses.
- A per-night estimate (how much apnea in this night) fed back to the minute model.
