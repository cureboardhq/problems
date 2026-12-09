"""Score submissions of a problem.

    python scripts/score.py <problem> <data dir> [submission name ...] [--update]

Without names, scores every submission. Prints a Markdown table (for the job summary).
With --update, writes problems/<problem>/leaderboard.json and re-runs only submissions whose
files changed since they were last scored.
"""
import datetime, json, pathlib, subprocess, sys, tempfile, time

import numpy as np

TIMEOUT = 45 * 60
args = [a for a in sys.argv[1:] if not a.startswith("--")]
update = "--update" in sys.argv
problem, data = args[0], pathlib.Path(args[1])
root = pathlib.Path("problems") / problem
meta = json.loads((root / "problem.json").read_text())
board_file = root / "leaderboard.json"
board = json.loads(board_file.read_text()) if board_file.exists() else {"problem": problem, "entries": []}
known = {e["submission"]: e for e in board["entries"]}
names = args[2:] or sorted(p.name for p in (root / "submissions").iterdir() if p.is_dir())
y_test = np.load(data / "y_test.npy").astype(np.float64)


def tree(path):
    r = subprocess.run(["git", "rev-parse", f"HEAD:{path}"], capture_output=True, text=True)
    return r.stdout.strip() or None


rows, failed = [], []
for name in names:
    sub = root / "submissions" / name
    if not (sub / "solution.py").exists():
        failed.append((name, "no solution.py"))
        continue
    info = json.loads((sub / "submission.json").read_text()) if (sub / "submission.json").exists() else {}
    h = tree(sub)
    if update and h and known.get(name, {}).get("tree") == h:
        continue
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "pred.npy"
        start = time.time()
        try:
            run = subprocess.run([sys.executable, "scripts/run.py", str(sub), str(data), str(out)],
                                 timeout=TIMEOUT, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            failed.append((name, f"longer than {TIMEOUT // 60} minutes"))
            continue
        if run.returncode != 0:
            failed.append((name, (run.stderr.strip().splitlines() or ["error"])[-1][:300]))
            continue
        pred = np.load(out)
        seconds = round(time.time() - start)
    err = pred - y_test
    entry = {
        "submission": name,
        "author": info.get("author", ""),
        "title": info.get("title", name),
        "kind": info.get("kind", "entry"),
        "score": round(float(np.abs(err).mean()), 3),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
        "r": round(float(np.corrcoef(pred, y_test)[0, 1]), 4),
        "seconds": seconds,
        "tree": h,
        "scored": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
    }
    known[name] = entry
    rows.append(entry)

label = meta["metric"]["label"]
print(f"## {meta['title']}\n")
if rows:
    print(f"| Submission | {label} | RMSE | r | Time |\n|---|---|---|---|---|")
    for e in rows:
        print(f"| {e['submission']} | **{e['score']}** | {e['rmse']} | {e['r']} | {e['seconds']} s |")
for name, why in failed:
    print(f"\n**{name} failed:** {why}")

if update:
    present = {p.name for p in (root / "submissions").iterdir() if p.is_dir()}
    entries = [e for n, e in known.items() if n in present]
    entries.sort(key=lambda e: e["score"], reverse=meta["metric"]["better"] == "higher")
    board = {"problem": problem, "metric": meta["metric"], "entries": entries}
    board_file.write_text(json.dumps(board, indent=2) + "\n")
sys.exit(1 if failed else 0)
