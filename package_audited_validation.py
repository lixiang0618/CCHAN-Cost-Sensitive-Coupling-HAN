"""Package a validation-only job for the zzh Kaggle account."""

import argparse
import ast
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    launcher = [
        "import importlib.util, subprocess, sys, unittest",
        "from pathlib import Path",
        "from types import ModuleType",
        "if importlib.util.find_spec('torch_geometric') is None:",
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'torch-geometric==2.7.0', '-q'])",
    ]
    for name in ("audited_graph", "audited_experiment", "test_audited"):
        source = (root / f"{name}.py").read_text(encoding="utf-8")
        ast.parse(source)
        launcher.extend([
            f"module = ModuleType({name!r})",
            f"sys.modules[{name!r}] = module",
            f"exec(compile({source!r}, {name + '.py'!r}, 'exec'), module.__dict__)",
        ])
    launcher.extend([
        "suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules['test_audited'])",
        "if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():",
        "    raise SystemExit(1)",
        "root, = {path.parent for path in Path('/kaggle/input').rglob('hospital_attributes.csv')}",
        "sys.argv = ['audited_experiment.py', str(root), '/kaggle/working', '--validate-real']",
        "sys.modules['audited_experiment'].main()",
    ])
    script = "\n".join(launcher) + "\n"
    ast.parse(script)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "validation.py").write_text(script, encoding="utf-8")
    metadata = {
        "id": "callingzeng/cchan-audited-validation", "title": "CCHAN Audited Validation",
        "code_file": "validation.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["callingzeng/cchan-audited-inputs"],
        "competition_sources": [], "kernel_sources": [],
    }
    (args.destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
