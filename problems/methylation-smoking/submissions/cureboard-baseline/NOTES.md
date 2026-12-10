# Notes

What this does: Baseline: keep the 5,000 CpGs whose methylation differs most between smokers and never smokers in the training set, then an L2-penalised logistic regression.

Score when the problem opened: AUROC 0.900.

Ideas left for the next person:
- Published smoking marks (AHRR cg05575921, F2RL3 cg03636183...) alone already score high: how far does a short list go?
- Former smokers are the hard part: look at their scores apart.
- Elastic net instead of ridge, to keep a short readable list of sites.
