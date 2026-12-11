# Notes

What this does: Baseline: imagining a hand movement weakens the mu (8-13 Hz) and beta (13-30 Hz) rhythms over the opposite side of the brain. For each trial, the log power in these bands on every channel, centred on the person's own average (people differ a lot), then a regularised logistic regression.

Score when the problem opened: AUROC 0.643 (AUPRC 0.629).

Ideas left for the next person:
- Common spatial patterns (CSP) or covariance matrices on the tangent space, after aligning each person's data.
- A compact convolutional network such as EEGNet, trained across people.
- Use only the channels over the motor cortex (C3, C4, Cz and neighbours) to reduce noise.
