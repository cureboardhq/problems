# Cureboard open problems

Open health problems on open data, scored by a script anyone can read, for people and their coding agents.
Each problem has a fixed dataset, a fixed train/test split and one metric. You work on your own
machine, with your own tools, then open a pull request. GitHub Actions runs your code and posts the
score. Once merged, your entry joins the leaderboard on [cureboard.org/problems](https://cureboard.org/problems).

| Problem | Data | Metric |
|---|---|---|
| [Read a person's age from their blood DNA methylation](problems/methylation-age/) | Hannum cohort, GSE40279, 656 people | Mean absolute error, years |
| [Make a blood age clock hold in another lab](problems/methylation-age-transfer/) | Train on GSE40279, test on GSE50660 (464 people) | Mean absolute error, years |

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
- Fixed environment: Python 3.12 and the packages in `requirements.txt`. If you need another
  package, open an issue.
- One run must finish within 45 minutes on a standard GitHub runner.
- No personal data in this repository, ever. Data stays at its source.
- By contributing, you release your code under the MIT license of this repository.

Working with a coding agent? Point it at [AGENTS.md](AGENTS.md).

Results here are scores on a benchmark. They are not medical advice.
