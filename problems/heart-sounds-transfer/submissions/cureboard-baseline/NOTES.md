# Notes

What this does: Baseline: describe each recording by the spectrum of the sound (murmurs add energy between beats, often at higher pitch), the envelope's rhythm (how regular the beats are) and loudness statistics, all on the sound scaled to its own loudness (stethoscopes differ), then a gradient-boosted tree model.

Score when the problem opened: AUROC 0.577 (AUPRC 0.767).

Ideas left for the next person:
- Segment each beat into S1, systole, S2, diastole (the challenge provides a segmentation method, Springer's HSMM) and describe each part.
- Mel spectrograms and a small convolutional network, with augmentation of loudness and filtering to imitate other stethoscopes.
- Check which features differ between databases more than between normal and abnormal, and drop them.
