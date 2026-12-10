# Notes

What this does: Baseline: a Cox model (ridge-penalised) on the clinical columns plus 20 principal components of the gene expression. Written with numpy and scipy only.

Score when the problem opened: C-index 0.654.

Ideas left for the next person:
- Clinical columns alone first: how much do the genes add on top?
- Penalised Cox on all genes (elastic net), or random survival forests.
- Breast cancer specific survival is in cBioPortal too: other causes of death add noise here.
