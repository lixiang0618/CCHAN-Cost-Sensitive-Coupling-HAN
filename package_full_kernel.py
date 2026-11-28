"""Package the two experiment modules as a single Kaggle script."""

import argparse
import ast
import json
from pathlib import Path


def package(destination, figure7=False):
    source = Path(__file__).resolve().parent
    base = (source / "experiment.py").read_text(encoding="utf-8")
    full = (source / "full_experiment.py").read_text(encoding="utf-8")
    ast.parse(base)
    ast.parse(full)
    # Register the base module before importing it so both scripts retain their own globals.
    launcher = (
        "import sys\nfrom types import ModuleType\n"
        "module = ModuleType('experiment')\n"
        "sys.modules['experiment'] = module\n"
        f"exec(compile({base!r}, 'experiment.py', 'exec'), module.__dict__)\n"
        + ("sys.argv = [sys.argv[0], '--figure7-in-sample']\n" if figure7 else "")
        + f"exec(compile({full!r}, 'full_experiment.py', 'exec'))\n"
    )
    ast.parse(launcher)
    metadata = json.loads((source / "kernel-metadata.json").read_text(encoding="utf-8"))
    if figure7:
        metadata.update(id="callingzeng/cchan-figure-7-in-sample", title="CCHAN Figure 7 In Sample")
    else:
        metadata.update(id="callingzeng/cchan-full-reproduction", title="CCHAN Full Reproduction")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "experiment.py").write_text(launcher, encoding="utf-8")
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--figure7-in-sample", action="store_true")
    args = parser.parse_args()
    package(args.destination, args.figure7_in_sample)
