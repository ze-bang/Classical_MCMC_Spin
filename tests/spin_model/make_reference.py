#!/usr/bin/env python3
"""Regenerate tests/data/spin_model/ from spin_model, the reference reader of the spin_model/1 format.

Nothing in the build or the tests runs Python; this script only refreshes the committed test data. Run it where
spin_model (and numpy) can be imported:

    PYTHONPATH=/path/to/spin_model python3 tests/spin_model/make_reference.py [--commit <spin_model commit>]

It writes, under tests/data/spin_model/:
  examples/<name>.json       the explicit form (terms as written) of every example shipped with spin_model
  ground_states/<name>.json  the explicit form of each lattice-form file in lattice/
  reference.json             for every model: its model hash, and spin_model.classical_energy of 100
                             configurations, for both classical spin lengths (S and sqrt(S(S+1)))

The configurations come from a splitmix64 stream (seed 20261203 + 7919 c for configuration c, N directions drawn
in site order, z = 2u - 1, phi = 2 pi u'), which tests/test_spin_model_file.cpp regenerates in C++.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import sys
from pathlib import Path

import numpy
import spin_model as sm

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "spin_model"
N_CONFIGS = 100
MASK = (1 << 64) - 1


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def uniform(self) -> float:
        return (self.next() >> 11) * (1.0 / 9007199254740992.0)


def config_seed(c: int) -> int:
    return 20261203 + 7919 * c


def directions(seed: int, n: int) -> list:
    rng = SplitMix64(seed)
    out = []
    for _ in range(n):
        z = 2.0 * rng.uniform() - 1.0
        phi = 2.0 * math.pi * rng.uniform()
        r = math.sqrt(max(0.0, 1.0 - z * z))
        out.append([r * math.cos(phi), r * math.sin(phi), z])
    return out


def write_explicit(model, description: str, path: Path) -> None:
    """The explicit form (Model.to_dict) with one term per line; floats as repr, so they read back exactly."""
    d = model.to_dict()
    d["description"] = description
    head = ["format", "name", "energy_unit", "description", "N", "S"]
    lines = ["{"]
    for k in head:
        lines.append(f" {json.dumps(k)}: {json.dumps(d[k])},")
    lines.append(' "terms": [')
    terms = [json.dumps(t, separators=(", ", ": ")) for t in d["terms"]]
    lines.append(",\n".join("  " + t for t in terms))
    lines.append(" ],")
    rest = [k for k in d if k not in head and k != "terms"]
    for i, k in enumerate(rest):
        lines.append(f" {json.dumps(k)}: {json.dumps(d[k], separators=(', ', ': '))}" + ("," if i < len(rest) - 1 else ""))
    lines.append("}")
    path.write_text("\n".join(lines) + "\n")
    back = sm.load(str(path))
    if back.hash != model.hash:
        raise SystemExit(f"{path}: the written explicit form does not reproduce the model hash")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", default=None, help="spin_model commit to record (default: spin_model.commit())")
    args = ap.parse_args()
    commit = args.commit or sm.commit()

    (DATA / "examples").mkdir(parents=True, exist_ok=True)
    (DATA / "ground_states").mkdir(parents=True, exist_ok=True)
    models = []   # (name, relative file, Model)
    for name in sm.examples.names():
        doc = sm.examples.document(name)
        m = sm.examples.load(name)
        rel = f"examples/{name}.json"
        write_explicit(m, f"Explicit form of the spin_model example '{name}' (spin_model {commit}). "
                          + doc.get("description", ""), DATA / rel)
        models.append((name, rel, m))
    for src in sorted((DATA / "lattice").glob("*.json")):
        doc = json.loads(src.read_text())
        m = sm.load(doc)
        rel = f"ground_states/{src.stem}.json"
        write_explicit(m, f"Explicit form of lattice/{src.name} (spin_model {commit}). "
                          + doc.get("description", ""), DATA / rel)
        models.append((src.stem, rel, m))

    out = {
        "generator": "tests/spin_model/make_reference.py",
        "spin_model_version": sm.__version__,
        "spin_model_commit": commit,
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "configurations": {"count": N_CONFIGS, "rng": "splitmix64",
                           "seed": "20261203 + 7919 c", "direction": "z = 2u - 1, phi = 2 pi u', in site order"},
        "models": [],
    }
    for name, rel, m in models:
        rec = {"name": name, "file": rel, "N": m.N, "model_hash": m.hash, "energies": {}}
        for length in ("S", "quantum"):
            rec["energies"][length] = [sm.classical_energy(m, directions(config_seed(c), m.N), length=length)
                                       for c in range(N_CONFIGS)]
        out["models"].append(rec)
        print(f"{name:28s} N = {m.N:3d}  hash {m.hash[:16]}  E_0(S) = {rec['energies']['S'][0]!r}")
    (DATA / "reference.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {len(models)} models to {DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
