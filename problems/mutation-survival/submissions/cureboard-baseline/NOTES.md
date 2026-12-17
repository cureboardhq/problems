# Notes

What this does: fits a gradient-boosted tree model on the logarithm of the follow-up time of the
patients who died, and uses minus that prediction as the risk score. It throws away the patients who
are still alive, which is most of the information: beating it is not hard.

Ideas left for the next person: a Cox model on the cancer type columns alone is a strong reference,
and tells how much the mutations add. The panel is sparse, so counting mutations by pathway, or
keeping only the genes mutated in at least 1% of the tumours, reduces the noise.
