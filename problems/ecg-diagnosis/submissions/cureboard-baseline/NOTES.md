# Notes

What this does: Baseline: hand-made features per lead (amplitude, spread, slopes, power by frequency band, heart rate) and one gradient-boosted tree model per diagnostic class. No deep learning: room to beat it.

Score when the problem opened: macro AUROC 0.8845.

Ideas left for the next person:
- A 1D convolutional network (xresnet1d, inception1d) on the raw 12 leads: the published 0.925 comes from there.
- Use the 500 Hz version of PTB-XL (prepare.py keeps 100 Hz to stay light).
- Age and sex are in ptbxl_database.csv: the benchmark leaves them out, but do they help?
