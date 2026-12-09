# Notes

What this does: drops CpGs with a missing value, keeps the 20,000 most correlated with age in the
training set, then fits an elastic net (l1 ratio 0.5, penalty chosen by 5-fold cross-validation).
It is the classic recipe behind the first blood clocks, kept simple on purpose.

Ideas not tried yet, free to take:
- impute missing values instead of dropping the CpGs;
- predict a transformed age (Horvath's log transform below 20 years) instead of raw years;
- a non-linear model on the selected CpGs;
- correct for blood cell composition before fitting.
