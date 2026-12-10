# Notes

What this does: Baseline: hand-made features per lead (amplitude, spread, slopes, power by frequency band, heart rate) and a gradient-boosted tree regression for age. No deep learning: room to beat it.

Score when the problem opened: MAE 9.91 years (RMSE 12.47, r 0.69).

Ideas left for the next person:
- A convolutional network on the raw leads; published ECG-age models reach about 7 years of error on larger sets.
- Children are in the data: a separate model for under 18s?
- Predict the age gap rather than the age, and look at what it says about heart disease labels.
