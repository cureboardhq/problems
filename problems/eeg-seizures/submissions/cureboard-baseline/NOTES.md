# Notes

What this does: Baseline: for each channel, the power in the classic EEG bands, line length (seizures make the trace larger and busier) and variance, each compared with the person's own typical window, then a gradient-boosted tree model.

Score when the problem opened: AUROC 0.866 (AUPRC 0.617).

Ideas left for the next person:
- Spectrograms per channel and a small convolutional network, trained with leave-one-person-out validation.
- Features that do not depend on where the seizure starts: sort the channels by power, or pool over channels.
- Train on shorter windows (2 to 4 s) and average the scores over each 10-second window.
