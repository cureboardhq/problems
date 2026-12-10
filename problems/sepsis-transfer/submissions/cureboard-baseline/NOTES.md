# Notes

What this does: Baseline: summarise each variable over the first 24 hours (last, first, min, max, mean, how often measured), then a gradient-boosted tree model, which copes with the missing values by itself.

Score when the problem opened: AUROC 0.681 on hospital B.

Ideas left for the next person:
- Check the gap first: cross-validated AUROC on hospital A against the score on hospital B.
- Features that travel: ranks or z-scores within each hospital instead of raw values.
- Which variables are measured differently between the two hospitals? Drop or recalibrate them.
