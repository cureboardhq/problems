# Notes

The same recipe as the baseline of `methylation-age`: drop CpGs with a missing value, keep the
20,000 most correlated with age in the training cohort, fit an elastic net. Nothing is done about
the change of lab, so the gap between this score and the one on `methylation-age` shows what moving
to new people costs.

Ideas not tried yet, free to take:
- normalise each person's beta values (quantile normalisation, BMIQ) so both labs look alike;
- drop CpGs known to move with smoking (the test cohort has many smokers);
- correct for blood cell composition in both cohorts;
- check the bias by age: the test cohort is 38 to 67, the training one 19 to 101.

Scored by the public check on 9 Dec 2026: compare with `methylation-age` to see what the change of lab costs.
