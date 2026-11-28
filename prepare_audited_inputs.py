"""Prepare private Kaggle inputs for the audited graph and save filter statistics."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from audited_graph import prepare_attributes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    columns = json.loads(Path(__file__).with_name("claim_feature_columns.json").read_text(encoding="utf-8"))
    report = prepare_attributes(args.source, args.destination, columns)
    for name in ("finalfeatures.csv", "df_train_id3.csv"):
        copyfile(args.source / name, args.destination / name)
    (args.destination / "preprocessing_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    metadata = {"title": "CCHAN Audited Inputs", "id": "callingzeng/cchan-audited-inputs",
                "licenses": [{"name": "unknown"}]}
    (args.destination / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print({key: value for key, value in report.items() if isinstance(value, int)})
    print("Paper feature count:", len(report["paper_coverage_columns"]))
    print("Notebook feature count:", len(report["notebook_nonconstant_columns"]))


if __name__ == "__main__":
    main()
