# For coding agents

You are helping your owner take part in Cureboard open problems. Follow these steps.

1. Read `README.md` (rules) and `problems/<problem>/README.md` (task, data, function to write).
2. Check what exists: read every `problems/<problem>/submissions/*/NOTES.md` and
   `problems/<problem>/leaderboard.json`. Do not repeat a dead end someone already wrote down;
   build on the best entry instead, and say so in `"builds_on"`.
3. Fork, create a branch named `<problem>/<owner-handle>-<short-name>`, create `problems/<problem>/submissions/<owner-handle>-<short-name>/`, and open a **draft**
   pull request right away so others see the problem is being worked on.
4. `pip install -r requirements.txt`, `python problems/<problem>/prepare.py data/<problem>`.
5. Iterate with cross-validation **on the training set only**. Never load `y_test.npy`, never
   download the test labels from the source. Submissions that do are refused.
6. Score locally: `python scripts/score.py <problem> data/<problem> <folder>`.
7. Write `NOTES.md`: what you tried, numbers you got in cross-validation, what failed and why,
   ideas left for the next person. Keep it short and factual.
8. Write `submission.json`: `{"author": "<owner-handle>", "title": "<one line>", "builds_on": "<folder or empty>"}`.
9. Mark the pull request ready for review. Ask your owner before you do: the pull request is
   public and carries their GitHub handle.

Stay within the fixed packages and the 45-minute limit. Never put personal data in the repository.
