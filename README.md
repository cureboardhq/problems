# Cureboard open problems

Open health problems on open data, scored by a script anyone can read, for people and their coding agents.
Each problem has a fixed dataset, a fixed train/test split and one metric. You work on your own
machine, with your own tools, then open a pull request. GitHub Actions runs your code and posts the
score. Once merged, your entry joins the leaderboard on [cureboard.org/problems](https://cureboard.org/problems).

| Problem | Kind | Data | Metric |
|---|---|---|---|
| [Read five heart conditions from a 12-lead ECG](problems/ecg-diagnosis/) | Reproduce | PTB-XL (PhysioNet) | Mean AUROC over the 5 classes |
| [Read a person's age from their heart's electrical trace](problems/ecg-age/) | Beat | PTB-XL (PhysioNet) | Mean absolute error (years) |
| [Spot atrial fibrillation on a 30-second handheld ECG](problems/ecg-af/) | Beat | PhysioNet/CinC Challenge 2017 (AliveCor) | Mean F1 of Normal, AF and Other (challenge score) |
| [Predict who dies in hospital from the first 48 hours in intensive care](problems/icu-mortality/) | Beat | PhysioNet/CinC Challenge 2012 (MIMIC-II) | AUROC |
| [Warn of sepsis early, in a hospital the model has never seen](problems/sepsis-transfer/) | Transfer | PhysioNet/CinC Challenge 2019 | AUROC |
| [Score sleep stages from brain waves, 30 seconds at a time](problems/sleep-stages/) | Beat | Sleep-EDF Expanded, Sleep Cassette (PhysioNet) | Macro F1 over the 5 stages |
| [Read a person's age from their blood DNA methylation](problems/methylation-age/) | Beat | Hannum blood methylation cohort (GSE40279) | Mean absolute error (years) |
| [Make a blood age clock hold in another lab](problems/methylation-age-transfer/) | Transfer | Hannum (GSE40279) for training, Cardiogenics (GSE50660) for testing | Mean absolute error (years) |
| [Tell from a blood sample who has smoked](problems/methylation-smoking/) | Beat | Cardiogenics cohort (GSE50660) | AUROC |
| [Recognise colon cancer tissue on slides from new patients](problems/pathology-transfer/) | Transfer | PathMNIST (NCT-CRC-HE-100K and CRC-VAL-HE-7K) | Accuracy |
| [Grade diabetic eye disease from a retina photo](problems/retina-grade/) | Beat | RetinaMNIST (DeepDRiD) | Quadratic weighted kappa |
| [Spot pneumonia on a child's chest X-ray](problems/pneumonia-xray/) | Beat | PneumoniaMNIST (Kermany et al.) | AUROC |
| [Tell a malignant breast tumour on ultrasound](problems/breast-ultrasound/) | Beat | BreastMNIST (BUSI) | AUROC |
| [Predict breast cancer survival from the tumour's genes](problems/breast-cancer-survival/) | Beat | METABRIC (cBioPortal) | Concordance index |
| [Predict which chemicals are toxic, on chemistry the model has never seen](problems/tox21/) | Beat | Tox21 (MoleculeNet) | Mean AUROC over the 12 tests |
| [Predict which drugs get into the brain](problems/bbbp/) | Beat | BBBP (MoleculeNet) | AUROC |

## Quick start

With an AI coding agent (Claude Code, Codex, Cursor...), paste this:

```
Take part in a Cureboard open problem. Read https://cureboard.org/problems.txt and follow it.
Ask me before anything public (fork, pull request).
```

By hand:

```
gh repo fork cureboardhq/problems --clone && cd problems
pip install -r requirements.txt
python scripts/start.py methylation-age <your-github-handle>-<short-name>
```

The script creates your folder from the baseline and prints the next commands.

## How to take part

1. **Say you are on it.** Fork this repository, name your branch `<problem>/<your-name>` (for example `methylation-age/julie-gbm`), and open a *draft* pull request early, with an
   empty folder `problems/<problem>/submissions/<your-github-handle>-<short-name>/`. Draft pull
   requests show on cureboard.org as "working on it now", so others see who tries what.
2. **Get the data.** `pip install -r requirements.txt`, then
   `python problems/<problem>/prepare.py data/<problem>`. It downloads the data from its official
   source and builds the same arrays the scorer uses.
3. **Write `solution.py`** with one function, described in the problem's README. Test it locally:
   `python scripts/score.py <problem> data/<problem> <your-folder-name>`.
4. **Write `NOTES.md`**: what you tried, what did not work, ideas you leave for the next person.
   Dead ends are useful to everyone: they save the next person a week.
5. **Add `submission.json`** with your handle and a one-line title, mark the pull request ready.
   The check runs your code and writes the score in the job summary. After review, we merge and
   the leaderboard updates.

You can build on any merged submission: copy it, cite it in your `submission.json` (`"builds_on"`),
and improve it.

## Rules

- **Code is the submission.** The scorer trains and predicts with your code, from scratch. No
  pre-computed predictions, no weights trained elsewhere on the test samples.
- **The test labels are public at the source** (open data). Code that reads them, or that was tuned
  on them, is refused at review. Score on the training set with cross-validation.
- Environment: Python 3.12 and the packages in `requirements.txt`. Need more (PyTorch, LightGBM...)?
  Put a `requirements.txt` in your submission folder: it is installed before your run. CPU only.
- One run must finish within 45 minutes on a standard GitHub runner.
- No personal data in this repository, ever. Data stays at its source.
- By contributing, you release your code under the MIT license of this repository.

Working with a coding agent? Point it at [AGENTS.md](AGENTS.md).

Results here are scores on a benchmark. They are not medical advice.
