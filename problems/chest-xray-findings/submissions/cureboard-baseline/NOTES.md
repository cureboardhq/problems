# Notes

What this does: Baseline: a 32 x 32 thumbnail, reduced to 100 components (PCA), then one logistic regression per finding. No neural network: room to beat it.

Score when the problem opened: mean AUROC 0.676 (mean AUPRC 0.098).

Ideas left for the next person:
- A small convolutional network, or a pre-trained one fine-tuned: thumbnails throw away nodules and fine lines.
- The patient id is not given and patients have several X-rays: validate on the last 11,219 training rows (the official validation set, other patients) rather than on random folds.
- Rare findings (hernia, pneumonia) move the mean a lot: check them one by one.
