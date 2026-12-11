# Notes

What this does: Baseline: find each step from the total force under each foot (the foot touches the ground when the force rises above a threshold), then measure the rhythm of walking: stride time, stance and swing time, how much they vary from one stride to the next (larger in Parkinson's disease), how the two feet alternate, and the shape of the force. A random forest, as the training set is small.

Score when the problem opened: AUROC 0.749 (AUPRC 0.803).

Ideas left for the next person:
- Centre of pressure under each foot from the 8 sensors, and how it travels during a step.
- Leave-one-study-out on the training studies (Ga versus Ju) to choose features that travel.
- Fewer, sturdier features: with 101 training people, a large model overfits.
