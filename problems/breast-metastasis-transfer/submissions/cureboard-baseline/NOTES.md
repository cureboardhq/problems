# Notes

What this does: Baseline: log2 of the expression, each array centred and scaled on its own (so the two cohorts compare), then a ridge-penalised Cox model on 20 principal components. numpy and scipy only.

Score when the problem opened: C-index 0.5815.

Ideas left for the next person:
- Two dead ends, both tried here: a Cox score-test screening of the 100 most associated probe sets scored 0.5718, and gene ranks within each woman with components learnt on both cohorts scored 0.5512.
- 200 women and 46 metastases is little to fit on: published signatures (the 76-gene one, the 70-gene one, proliferation metagenes) were built on larger cohorts and reach a higher concordance on TRANSBIG. Computing a published signature by hand is a legitimate entry here.
- Proliferation genes carry most of the prognosis in node-negative disease: a single metagene may beat a model with hundreds of free parameters.
- The follow-up is longer in TRANSBIG (median 144 months against 90), so late metastases weigh more there than in training.
