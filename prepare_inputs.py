"""Prepare the minimal private Kaggle input files from the workspace CSVs."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from shutil import copyfile


def prepare(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    patient = "个人编码"
    columns = [patient, "医院编码", "出院诊断病种名称"]
    amounts = defaultdict(float)
    with (
        (source / "df_train.csv").open(encoding="utf-8-sig", newline="") as claims,
        gzip.open(destination / "claim_graph.csv.gz", "wt", encoding="utf-8", newline="") as graph,
    ):
        writer = csv.DictWriter(graph, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in csv.DictReader(claims):
            writer.writerow(row)
            amounts[row[patient]] += float(row["本次审批金额"] or 0)

    with (destination / "approval_amount.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([patient, "approval_amount_raw"])
        writer.writerows(amounts.items())

    for name in ("finalfeatures.csv", "df_train_id3.csv"):
        copyfile(source / name, destination / name)
    metadata = {
        "title": "CCHAN Reproduction Inputs",
        "id": "callingzeng/cchan-reproduction-inputs",
        "licenses": [{"name": "unknown"}],
    }
    (destination / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
