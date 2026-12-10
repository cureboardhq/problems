"""Scaffold split for molecule problems (needs RDKit)."""
import collections, csv

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def scaffold_split(here, out, molecules, test_share=0.2):
    """{id: "train" | "test"} from here/split.csv. If the file is missing (a new problem), build it:
    molecules grouped by Bemis-Murcko scaffold, the biggest groups go to train until 80% is reached,
    the rest to test. Unreadable molecules are left out. The new file is written to out/split.csv,
    to be committed next to prepare.py; from then on it never changes."""
    frozen = here / "split.csv"
    if frozen.exists():
        return {r["id"]: r["set"] for r in csv.DictReader(open(frozen))}
    groups = collections.defaultdict(list)
    for mol_id, smiles in molecules:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            groups[MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)].append(mol_id)
    total = sum(len(g) for g in groups.values())
    split, train = {}, 0
    for scaffold, ids in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        side = "train" if train + len(ids) <= (1 - test_share) * total else "test"
        train += len(ids) if side == "train" else 0
        split.update({i: side for i in ids})
    with open(out / "split.csv", "w") as f:
        f.write("id,set\n" + "".join(f"{i},{s}\n" for i, s in split.items()))
    print("built a new split.csv in", out, "- commit it next to prepare.py", flush=True)
    return split
