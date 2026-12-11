# Notes

What this does: Baseline: the timing of each beat (RR interval before and after, compared with the local and the person's average rhythm) and a coarse copy of its shape, then a gradient-boosted tree model with balanced class weights. Timing features are relative to each person's own rhythm, so they carry over to new people.

Score when the problem opened: macro F1 0.528 (accuracy 0.896).

Ideas left for the next person:
- Better timing features: RR intervals over longer stretches, prematurity relative to a running median.
- A small convolutional network on the beat window, trained with class weights; check it on held-out people (GroupKFold).
- Unsupervised adaptation to each test person: cluster their beats, the large cluster is usually normal.
