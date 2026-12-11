# Notes

What this does: Baseline: a 32 x 32 thumbnail, each image scaled to mean 0 and spread 1 (the two hospitals expose X-rays differently), reduced to 100 components (PCA), then a logistic regression on the NIH "pneumonia" finding (column 6). No neural network: room to beat it.

Score when the problem opened: AUROC 0.794 (AUPRC 0.915). Trained on the NIH pneumonia label alone, the same model scored 0.529: the broader "looks like pneumonia" target is what carries over.

Ideas left for the next person:
- Use the other findings: consolidation and infiltration (columns 8 and 3) overlap with what paediatric radiologists call pneumonia.
- Unsupervised adaptation on the test images (their pixels, never their labels): histogram matching, batch-norm statistics.
- Children's chests are smaller and framed differently: crops and scale augmentation.
