# Notes

What this does: a small 1D ResNet (stem of 3 convs, then 4 residual blocks, widths 32-64-96-128,
kernel 7, ~0.4 M parameters) on the raw 12 leads, standardised per lead. Trained with AdamW and a
one-cycle schedule for 20 epochs on random 2.5 s crops (250 samples), BCE over the 5 classes. A test
ECG is scored by averaging the sigmoid outputs of 7 overlapping 2.5 s windows (stride 1.25 s), as
in Strodthoff et al. 2021. CPU only (PyTorch, CPU wheel). The number of epochs is set from a timing
of the first batches, to keep the run inside the 45-minute limit on a slow runner; on a fast
machine it is 20 (about 12 minutes on 4 threads of an Apple M-series CPU).

Local score with scripts/score.py: macro AUROC 0.9344, macro AUPRC 0.8346, 709 s on 4 threads of an
Apple M-series CPU. Scored once, after all choices were made on the holdout below.

What I tried (mean AUROC on a random 10% holdout of the training set, same split for all):
- Baseline (hand-made features + gradient-boosted trees): 0.902. Its test score is 0.8845, so this
  holdout reads about 0.02 high (random split, a patient can be on both sides).
- This network, 20 epochs: 0.9455 (0.922 after 4 epochs, 0.933 after 8, 0.943 after 12).
- Same with amplitude scaling and Gaussian noise augmentation: 0.9457, no real gain.
- Average of the two networks above: 0.9467 (+0.001 for twice the time).
- Rank blend of the network with the baseline trees: 0.9457 at 90/10, worse beyond. The trees add
  nothing the network does not already see.

Speed on 4 threads (Apple M-series): width 64-128-192-256 is 90 s per epoch on 2.5 s crops, the
same with 2 blocks per stage 190 s, on full 10 s signals 3-4 times slower. The small net (35 s per
epoch) was the one that fits comfortably.

Ideas left for the next person:
- An ensemble of 2-3 seeds or of different kernel sizes: the two-model average already gains a
  little; the 45-minute limit is the constraint, so measure the runner speed first.
- Inception1d or a deeper xresnet1d with fewer epochs; the published 0.925 is xresnet1d101.
- Use folds 1-8 / 9 of PTB-XL (the strat_fold column) instead of a random holdout, for a
  validation that separates patients.
- Age and sex from ptbxl_database.csv as extra inputs to the head.
