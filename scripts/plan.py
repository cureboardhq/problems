"""Which problems a workflow run must score, as a JSON list for a job matrix.

    python scripts/plan.py board          problems with a new, changed or removed submission
    python scripts/plan.py pr <base sha>  problems whose submissions this pull request changes
"""
import json, pathlib, subprocess, sys

problems = json.loads(pathlib.Path("problems.json").read_text())
if sys.argv[1] == "board":
    todo = [p for p in problems if subprocess.run(
        [sys.executable, "scripts/score.py", p, "--pending"], capture_output=True, text=True, check=True).stdout.strip() != "0"]
else:
    changed = subprocess.run(["git", "diff", "--name-only", sys.argv[2], "HEAD", "--", "problems/*/submissions/*"],
                             capture_output=True, text=True, check=True).stdout.split()
    touched = {path.split("/")[1] for path in changed if len(path.split("/")) > 4}
    todo = [p for p in problems if p in touched]
print(json.dumps(todo))
