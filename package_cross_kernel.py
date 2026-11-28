"""Package a private validation or fixed-fold Kaggle kernel."""

import argparse
import ast
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("task", choices=("validate", "Concat", "FM", "DCN", "Interactions"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    launcher = [
        "import importlib.util, os, shutil, subprocess, sys",
        "from pathlib import Path",
        "from types import ModuleType",
        "if importlib.util.find_spec('torch_geometric') is None:",
        "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'torch-geometric==2.7.0', '-q'])",
    ]
    for name in ("audited_graph", "audited_experiment", "cross_coupling", "cross_experiment"):
        source = (root / f"{name}.py").read_text(encoding="utf-8")
        ast.parse(source)
        launcher.extend([
            f"module = ModuleType({name!r})",
            f"sys.modules[{name!r}] = module",
            f"exec(compile({source!r}, {name + '.py'!r}, 'exec'), module.__dict__)",
        ])
    launcher.extend([
        "root, = {path.parent for path in Path('/kaggle/input').rglob('hospital_attributes.csv')}",
        f"task = {args.task!r}",
        "out = Path('/kaggle/working')",
        "child = os.environ.get('CCHAN_CROSS_WORKER')",
        "if child is not None and task == 'Interactions':",
        "    operator = ('FM', 'DCN')[int(child)]",
        "    sys.argv = ['cross_experiment.py', str(root), str(out), operator]",
        "    sys.modules['cross_experiment'].main()",
        "elif child is not None:",
        "    sys.argv = ['cross_experiment.py', str(root), str(out / f'worker-{child}'), task,",
        "                '--worker', child, '--workers', '2']",
        "    sys.modules['cross_experiment'].main()",
        "elif task == 'validate' or sys.modules['cross_experiment'].torch.cuda.device_count() < 2:",
        "    for operator in (('FM', 'DCN') if task == 'Interactions' else (task,)):",
        "        sys.argv = ['cross_experiment.py', str(root), str(out), operator]",
        "        sys.modules['cross_experiment'].main()",
        "else:",
        "    import pandas as pd",
        "    available = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1').split(',')",
        "    jobs = [subprocess.Popen([sys.executable, __file__], env={**os.environ,",
        "             'CUDA_VISIBLE_DEVICES': available[i], 'CCHAN_CROSS_WORKER': str(i)})",
        "            for i in range(2)]",
        "    statuses = [job.wait() for job in jobs]",
        "    if any(statuses):",
        "        raise RuntimeError(f'GPU worker exit statuses: {statuses}')",
        "    if task != 'Interactions':",
        "        for name in ('metrics', 'attention', 'budgets', 'storage'):",
        "            filename = f'cross_{task.lower()}_{name}.csv'",
        "            parts = [pd.read_csv(out / f'worker-{i}' / filename) for i in range(2)]",
        "            pd.concat(parts, ignore_index=True).to_csv(out / filename, index=False)",
        "        shutil.copyfile(out / 'worker-0' / f'cross_{task.lower()}_config.json',",
        "                        out / f'cross_{task.lower()}_config.json')",
        "        shutil.copyfile(out / 'worker-0' / f'cross_{task.lower()}_attention_trace.csv',",
        "                        out / f'cross_{task.lower()}_attention_trace.csv')",
        "        for i in range(2):",
        "            shutil.rmtree(out / f'worker-{i}')",
    ])
    script = "\n".join(launcher) + "\n"
    ast.parse(script)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "experiment.py").write_text(script, encoding="utf-8")
    metadata = {
        "id": f"callingzeng/cchan-cross-{args.task.lower()}", "title": f"CCHAN Cross {args.task}",
        "code_file": "experiment.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["callingzeng/cchan-audited-inputs"],
        "competition_sources": [], "kernel_sources": [],
    }
    (args.destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
