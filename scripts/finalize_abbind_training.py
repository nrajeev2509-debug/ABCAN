"""Merge mapped AB-Bind features with the existing 908-record feature cache."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "data" / "preprocessed"
BASE_CSV = PRE / "available_train_all_repaired.csv"
ADD_CSV = PRE / "ab_bind_train_candidates.csv"
BASE_CACHE = ROOT / "data" / "precomputed_available_train_all_repaired_v3.pt"
ADD_CACHE = ROOT / "data" / "precomputed_ab_bind_candidates.pt"
FINAL_CSV = PRE / "available_train_with_abbind.csv"
FINAL_CACHE = ROOT / "data" / "precomputed_available_train_with_abbind.pt"
SUMMARY = PRE / "ab_bind_merge_summary.json"
CONFIG = ROOT / "scripts" / "train_available_config.json"


def record_keys(records: list[dict]) -> list[str]:
    return [f"{str(row['pdb']).lower()}|{row['mutation']}" for row in records]


def main() -> None:
    base_df = pd.read_csv(BASE_CSV)
    add_df = pd.read_csv(ADD_CSV)
    base_cache = torch.load(BASE_CACHE, map_location="cpu", weights_only=False)
    add_cache = torch.load(ADD_CACHE, map_location="cpu", weights_only=False)
    base_records = base_cache["mapped_samples"]
    add_records = add_cache["mapped_samples"]

    if base_cache.get("unmapped_records"):
        raise ValueError("The existing base cache has unmapped records")
    if add_cache.get("unmapped_records"):
        raise ValueError(f"AB-Bind candidates still unmapped: {len(add_cache['unmapped_records'])}")
    if len(base_records) != len(base_df):
        raise ValueError("Base CSV and mapped feature-cache record counts differ")
    if len(add_records) != len(add_df):
        raise ValueError("AB-Bind candidate CSV and mapped feature-cache counts differ")

    base_keys = record_keys(base_records)
    add_keys = record_keys(add_records)
    if Counter(base_keys) != Counter(
        f"{str(row.pdb).lower()}|{row.mutation}" for row in base_df.itertuples()
    ):
        raise ValueError("Base cache keys do not match the existing source table")
    if len(set(add_keys)) != len(add_keys):
        raise ValueError("Duplicate PDB/mutation keys detected among AB-Bind additions")
    if set(base_keys) & set(add_keys):
        raise ValueError("AB-Bind contains duplicate PDB/mutation keys from the base data")
    if set(add_keys) != set(add_df["key"]):
        raise ValueError("Mapped AB-Bind keys do not exactly match the candidate table")

    add_df = add_df.copy()
    add_df["mapping_status"] = add_df["pdb"].eq("3bn9").map(
        {True: "mapped_chain_ids_resolved", False: "mapped_exact"}
    )
    final_df = pd.concat([base_df, add_df], ignore_index=True)
    final_records = base_records + add_records
    torch.save({"mapped_samples": final_records, "unmapped_records": []}, FINAL_CACHE)
    final_df.to_csv(FINAL_CSV, index=False)

    config = json.loads(CONFIG.read_text())
    config["data"]["source_file"] = str(FINAL_CSV.relative_to(ROOT)).replace("\\", "/")
    config["data"]["cache_file"] = str(FINAL_CACHE.relative_to(ROOT)).replace("\\", "/")
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")

    summary = json.loads(SUMMARY.read_text())
    summary.update({
        "ab_bind_records_successfully_mapped": len(add_records),
        "ab_bind_records_unmapped": 0,
        "base_records": len(base_records),
        "final_records": len(final_records),
        "final_complexes": len(set(row["pdb"] for row in final_records)),
        "final_source_file": str(FINAL_CSV.relative_to(ROOT)).replace("\\", "/"),
        "final_cache_file": str(FINAL_CACHE.relative_to(ROOT)).replace("\\", "/"),
        "training_config_updated": str(CONFIG.relative_to(ROOT)).replace("\\", "/"),
    })
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
