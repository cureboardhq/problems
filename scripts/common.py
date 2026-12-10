"""Download helpers shared by the prepare.py scripts. Standard library only."""
import concurrent.futures, pathlib, re, time, urllib.parse, urllib.request

HEADERS = {"User-Agent": "cureboard-problems (+https://github.com/cureboardhq/problems)"}
PHYSIONET_S3 = "https://physionet-open.s3.amazonaws.com"


def download(url, path, retries=5):
    """Fetch url to path (skipped if already there). Retries with a pause on network errors."""
    path = pathlib.Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r, open(part, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            part.rename(path)
            return path
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 + 3 * attempt)


def download_many(pairs, workers=24, label="files"):
    """Fetch many (url, path) pairs in parallel, printing progress."""
    pairs = list(pairs)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(lambda p: download(*p), pairs), 1):
            if done % 2000 == 0 or done == len(pairs):
                print(f"  {done}/{len(pairs)} {label}", flush=True)


def s3_keys(prefix, base=PHYSIONET_S3):
    """Every object key under prefix in a public S3 bucket (paged listing)."""
    keys, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        url = base + "/?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=120) as r:
            text = r.read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        token = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not token:
            return keys
        token = token.group(1)


MEDMNIST = "https://zenodo.org/records/10519652/files"


def medmnist(name, out):
    """A MedMNIST+ file (Zenodo, CC BY 4.0) as {train, val, test: (images, labels)}."""
    import numpy as np

    path = download(f"{MEDMNIST}/{name}.npz?download=1", out / "raw" / f"{name}.npz")
    with np.load(path) as z:
        return {part: (z[f"{part}_images"], z[f"{part}_labels"]) for part in ("train", "val", "test")}


def frozen_split(here, out, ids, strata, test_share=0.2, seed=20261210):
    """{id: "train" | "test"} from here/split.csv. If the file is missing (a new problem), draw it once:
    test_share of each stratum at random, written to out/split.csv, to be committed next to
    prepare.py; from then on it never changes."""
    import csv, random

    frozen = here / "split.csv"
    if frozen.exists():
        return {r["id"]: r["set"] for r in csv.DictReader(open(frozen))}
    rng = random.Random(seed)
    split, groups = {}, {}
    for i, s in zip(ids, strata):
        groups.setdefault(s, []).append(i)
    for s in sorted(groups, key=str):
        members = sorted(groups[s])
        rng.shuffle(members)
        cut = round(len(members) * test_share)
        split.update({i: "test" for i in members[:cut]})
        split.update({i: "train" for i in members[cut:]})
    with open(out / "split.csv", "w") as f:
        f.write("id,set\n" + "".join(f"{i},{split[i]}\n" for i in ids))
    print("built a new split.csv in", out, "- commit it next to prepare.py", flush=True)
    return split
