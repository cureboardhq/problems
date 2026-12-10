"""Score submissions of a problem.

    python scripts/score.py <problem> <data dir> [submission name ...] [--update]
    python scripts/score.py <problem> --pending

The metrics are in scripts/metrics.py. A submission folder may hold a requirements.txt: it is
installed before the run.

Without names, scores every submission. Prints a Markdown table (for the job summary).
With --update, writes problems/<problem>/leaderboard.json and re-runs only submissions whose
files changed since they were last scored.
"""
import datetime, json, pathlib, subprocess, sys, tempfile, time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from metrics import compute  # noqa: E402

TIMEOUT = 45 * 60
args = [a for a in sys.argv[1:] if not a.startswith("--")]
# --pending: only print how many submissions need scoring (no data needed), for the workflows.
pending_only = "--pending" in sys.argv
update = "--update" in sys.argv or pending_only
problem = args[0]
data = pathlib.Path(args[1]) if len(args) > 1 else None
root = pathlib.Path("problems") / problem
meta = json.loads((root / "problem.json").read_text())
board_file = root / "leaderboard.json"
board = json.loads(board_file.read_text()) if board_file.exists() else {"problem": problem, "entries": []}
known = {e["submission"]: e for e in board["entries"]}
names = args[2:] if len(args) > 2 else sorted(p.name for p in (root / "submissions").iterdir() if p.is_dir())
y_test = np.load(data / "y_test.npy").astype(np.float64) if not pending_only else None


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
    if pending_only:
        rows.append(name)
        continue
    extra_reqs = sub / "requirements.txt"
    if extra_reqs.exists():
        pip = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "-r", str(extra_reqs)],
                             capture_output=True, text=True, timeout=20 * 60)
        if pip.returncode != 0:
            failed.append((name, "requirements.txt: " + (pip.stderr.strip().splitlines() or ["pip failed"])[-1][:300]))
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
    try:
        numbers = compute(meta, pred, y_test)
    except ValueError as why:
        failed.append((name, str(why)))
        continue
    main = meta["metric"]["name"]
    entry = {
        "submission": name,
        "author": info.get("author", ""),
        "title": info.get("title", name),
        "kind": info.get("kind", "entry"),
        "builds_on": info.get("builds_on", ""),
        "score": numbers.pop(main),
        "extra": numbers,
        "seconds": seconds,
        "tree": h,
        "scored": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
    }
    known[name] = entry
    rows.append(entry)

if pending_only:
    present = {p.name for p in (root / "submissions").iterdir() if p.is_dir()}
    print(len(rows) + len(set(known) - present))
    sys.exit(0)

label = meta["metric"]["label"]
print(f"## {meta['title']}\n")
if rows:
    names_extra = list(rows[0]["extra"])
    print(f"| Submission | {label} | " + " | ".join(names_extra) + " | Time |")
    print("|---" * (len(names_extra) + 3) + "|")
    for e in rows:
        print(f"| {e['submission']} | **{e['score']}** | " + " | ".join(str(e["extra"][n]) for n in names_extra) + f" | {e['seconds']} s |")
for name, why in failed:
    print(f"\n**{name} failed:** {why}")

if update:
    present = {p.name for p in (root / "submissions").iterdir() if p.is_dir()}
    entries = [e for n, e in known.items() if n in present]
    entries.sort(key=lambda e: e["score"], reverse=meta["metric"]["better"] == "higher")
    board = {"problem": problem, "metric": meta["metric"], "entries": entries}
    board_file.write_text(json.dumps(board, indent=2) + "\n")
sys.exit(1 if failed else 0)
