"""Package a pinned-source CUDA verification or formal single-model job."""

import argparse
import ast
import json
from pathlib import Path


FILES = (
    "audited_graph.py", "audited_experiment.py", "adaptive_paths.py", "adaptive_experiment.py",
    "cross_coupling.py", "feature_cross_models.py", "feature_cross_run.py", "hetero_data.py",
    "hetero_baselines.py", "hetero_benchmark.py", "hetero_upstream.json", "verify_hetero_baselines.py",
)


BOOTSTRAP = """
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('/kaggle/temp/cchan-hetero')
root.mkdir(parents=True, exist_ok=True)
code = root / 'code'
code.mkdir(exist_ok=True)
for name, source in SOURCES.items():
    (code / name).write_text(source, encoding='utf-8')

def run(*args, cwd=None):
    subprocess.check_call(tuple(map(str, args)), cwd=cwd)

if TASK in ('han', 'hgt'):
    python = Path(sys.executable)
    run(python, '-m', 'pip', 'install', 'torch-geometric==2.7.0', '-q')
else:
    run(sys.executable, '-m', 'pip', 'install', 'uv', '-q')
    uv = (sys.executable, '-m', 'uv')
    env = root / 'env'
    run(*uv, 'venv', '--python', '3.11', env)
    python = env / 'bin/python'
    pip = (*uv, 'pip', 'install', '--python', python)
    run(*pip, '--index-url', 'https://download.pytorch.org/whl/cu118', 'torch==2.4.1')
    run(*pip, '--find-links', 'https://data.dgl.ai/wheels/cu118/repo.html', 'dgl==1.1.3+cu118',
        'numpy==1.26.4', 'scipy==1.11.4', 'pandas==2.2.3', 'scikit-learn==1.5.2',
        'pygsp==0.5.1', 'torch-geometric==2.6.1', 'networkx', 'tqdm')
    run(*pip, '--find-links', 'https://data.pyg.org/whl/torch-2.4.0+cu118.html',
        'torch-sparse==0.6.18+pt24cu118', 'torch-scatter==2.1.2+pt24cu118')
upstream = json.loads(SOURCES['hetero_upstream.json'])
vendor = root / 'vendor'
vendor.mkdir(exist_ok=True)
subpaths = {'magnn': ('/model/',), 'hgt': ('/pyHGT/',), 'simplehgn': ('/NC/benchmark/methods/baseline/',),
            'sehgnn': ('/hgb/',), 'hinormer': ('/model.py',), 'phgt': ('/models/', '/graph_coarsening/')}
models = [TASK] if TASK != 'verify' else list(upstream)
for name in models:
    item = upstream[name]
    dest = vendor / name
    dest.mkdir(exist_ok=True)
    run('git', 'init', '-q', cwd=dest)
    run('git', 'remote', 'add', 'origin', 'https://github.com/' + item['repository'] + '.git', cwd=dest)
    run('git', 'config', 'remote.origin.promisor', 'true', cwd=dest)
    run('git', 'config', 'remote.origin.partialclonefilter', 'blob:none', cwd=dest)
    if name in subpaths:
        run('git', 'sparse-checkout', 'set', '--no-cone', *subpaths[name], cwd=dest)
    else:
        run('git', 'sparse-checkout', 'set', '--no-cone', '/models/', '/utils/layers.py', cwd=dest)
    run('git', 'fetch', '--depth=1', '--filter=blob:none', 'origin', item['commit'], cwd=dest)
    run('git', 'checkout', '--detach', 'FETCH_HEAD', cwd=dest)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=dest, text=True).strip() == item['commit']

if TASK == 'verify':
    outcomes = {}
    for name in models:
        result = subprocess.run([str(python), str(code / 'verify_hetero_baselines.py'), str(vendor), name])
        outcomes[name] = result.returncode
    Path('/kaggle/working/hetero_validation.json').write_text(json.dumps(outcomes, indent=2))
    if any(outcomes.values()):
        raise SystemExit(1)
else:
    run(python, code / 'verify_hetero_baselines.py', vendor, TASK)
    inputs, = {path.parent for path in Path('/kaggle/input').rglob('hospital_attributes.csv')}
    out = Path('/kaggle/working/hetero-results')
    if not (inputs / 'SHA256SUMS').exists():
        # Kaggle can unpack gzip files on upload, so checksum the mounted
        # immutable files as seen by this job, in its own writable directory.
        import hashlib
        staging = root / 'inputs'
        staging.mkdir()
        names = ('finalfeatures.csv', 'df_train_id3.csv', 'hospital_attributes.csv', 'disease_attributes.csv')
        keys = 'audited_claim_keys.csv.gz' if (inputs / 'audited_claim_keys.csv.gz').exists() else 'audited_claim_keys.csv'
        for name in (*names, keys):
            (staging / name).symlink_to(inputs / name)
        lines = []
        for name in (*names, keys):
            with (staging / name).open('rb') as handle:
                lines.append(f'{hashlib.file_digest(handle, "sha256").hexdigest()}  {name}')
        (staging / 'SHA256SUMS').write_text('\\n'.join(lines) + '\\n')
        inputs = staging
    for prior in Path('/kaggle/input').rglob('hetero-results'):
        import shutil
        shutil.copytree(prior, out, dirs_exist_ok=True)
    for loss in LOSSES:
        run(python, code / 'hetero_benchmark.py', inputs, out, vendor, TASK, '--loss', loss,
            '--fold-start', FIRST_FOLD, '--fold-end', LAST_FOLD)
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("task", choices=("verify", "han", "magnn", "hgt", "simplehgn", "sehgnn", "hinormer", "phgt"))
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=10)
    parser.add_argument("--loss", choices=("BCE", "Cost-BCE"))
    args = parser.parse_args()
    if not 1 <= args.fold_start <= args.fold_end <= 10:
        parser.error("Fold range must lie inside 1–10")
    source = Path(__file__).resolve().parent
    bundle = {name: (source / name).read_text(encoding="utf-8") for name in FILES}
    for key, value in bundle.items():
        if key.endswith(".py"):
            ast.parse(value)
    losses = (args.loss,) if args.loss else ("BCE", "Cost-BCE")
    script = (f"SOURCES = {bundle!r}\nTASK = {args.task!r}\nLOSSES = {losses!r}\n"
              f"FIRST_FOLD = {args.fold_start}\nLAST_FOLD = {args.fold_end}\n") + BOOTSTRAP
    ast.parse(script)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "experiment.py").write_text(script, encoding="utf-8")
    suffix = "" if args.task == "verify" or (args.fold_start, args.fold_end, args.loss) == (1, 10, None) else (
        f"-{(args.loss or 'both').lower()}-f{args.fold_start}-{args.fold_end}")
    meta = {"id": f"callingzeng/cchan-hetero-{args.task}{suffix}", "title": f"CCHAN Hetero {args.task}{suffix}",
            "code_file": "experiment.py", "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [] if args.task == "verify" else ["callingzeng/cchan-audited-inputs"],
            "competition_sources": [], "kernel_sources": []}
    (args.destination / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
