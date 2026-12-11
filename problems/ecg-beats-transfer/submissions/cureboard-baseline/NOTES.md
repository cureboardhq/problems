# Notes

What this does: Baseline: the timing of each beat (RR interval before and after, compared with the local and the person's average rhythm) and a coarse copy of its shape, then a gradient-boosted tree model with balanced class weights. Timing features are relative to each person's own rhythm, so they carry over to new people.

Score when the problem opened: macro F1 0.624 (accuracy 0.957).

Ideas left for the next person:
- Normalise each beat by the recording's typical beat amplitude: gains differ between the two databases.
- Timing relative to each recording's own rhythm.
- Augment training beats with filtering and noise like another machine's.
