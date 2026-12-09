"""Start an entry: create your submission folder from the baseline, ready to edit.

    python scripts/start.py <problem> <your-github-handle>-<short-name>

Example: python scripts/start.py methylation-age julie-gbm
Copies the baseline solution.py, writes submission.json and a NOTES.md to fill in, then prints
the next commands (get the data, score locally, open the pull request).
"""
import json, pathlib, re, shutil, sys

if len(sys.argv) != 3:
    sys.exit(__doc__)
problem, name = sys.argv[1], sys.argv[2]
root = pathlib.Path("problems") / problem
if not (root / "problem.json").exists():
    known = ", ".join(sorted(p.name for p in pathlib.Path("problems").iterdir() if (p / "problem.json").exists()))
    sys.exit(f"Unknown problem '{problem}'. Open problems: {known}")
if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,60}", name):
    sys.exit("Use lowercase letters, digits and dashes for the name, like julie-gbm.")
folder = root / "submissions" / name
if folder.exists():
    sys.exit(f"{folder} already exists.")
folder.mkdir(parents=True)
shutil.copy(root / "submissions" / "cureboard-baseline" / "solution.py", folder / "solution.py")
handle = name.split("-")[0]
(folder / "submission.json").write_text(json.dumps(
    {"author": handle, "title": "One line: what your model does", "builds_on": "cureboard-baseline"}, indent=2) + "\n")
(folder / "NOTES.md").write_text(
    "# Notes\n\nWhat this does:\n\nWhat I tried (with cross-validation scores on the training set):\n\n"
    "What did not work, and why:\n\nIdeas left for the next person:\n")
print(f"""Created {folder}/ (solution.py is a copy of the baseline: change it).

Next:
  git checkout -b {problem}/{name}
  pip install -r requirements.txt
  python {root}/prepare.py data/{problem}
  python scripts/score.py {problem} data/{problem} {name}
  git add {folder} && git commit -m "{problem}: {name}" && git push -u origin {problem}/{name}
  gh pr create --draft --repo cureboardhq/problems --title "{problem}: {name}" --body "Working on it."
""")
