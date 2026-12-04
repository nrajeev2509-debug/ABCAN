"""Build frozen abCAN representations for an expanded normalized dataset.

The output format matches the existing ``train_egn_pipeline.py`` cache.  The
baseline model remains frozen; only its 128-dimensional representation and
prediction are materialized.  CUDA is used automatically when available.
"""

from __future__ import annotations

import argparse
import os
import tarfile
import tempfile
from pathlib import Path

import pandas as pd
import torch

from scripts.model import Decoder
from scripts.process_input import Proteins, completize, get_chains_dict


def _extract_archives(root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for archive in root.rglob("*.tar.gz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out_dir)
    for archive in root.rglob("*.tgz"):
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(out_dir)


def _find_pdb(structures: Path, pdb: str) -> Path | None:
    target = pdb.lower() + ".pdb"
    for path in structures.rglob("*.pdb"):
        if path.name.lower() == target:
            return path
    return None


def build(source_csv: str, cache_path: str, checkpoint: str, structures_root: str, device: str = "auto") -> None:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    torch_device = torch.device(device)
    print(f"Device: {torch_device}")

    root = Path(structures_root)
    extracted = root / "_extracted"
    if not any(extracted.rglob("*.pdb")):
        _extract_archives(root, extracted)

    df = pd.read_csv(source_csv)
    ckpt = torch.load(checkpoint, map_location=torch_device)
    cfg = type("Config", (), ckpt["config"])()
    cfg.use_enhancements = False
    model = Decoder(cfg).to(torch_device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    protein_cache = {}
    mapped, unmapped = [], []
    with tempfile.TemporaryDirectory() as _:
        for idx, row in df.iterrows():
            pdb = str(row["pdb"]).strip().lower()
            partners = str(row["partners"]).strip()
            mutation = str(row["mutation"]).strip()
            try:
                if pdb not in protein_cache:
                    pdb_path = _find_pdb(extracted, pdb) or _find_pdb(root, pdb)
                    if pdb_path is None:
                        raise FileNotFoundError(f"PDB {pdb} not found")
                    protein_cache[pdb] = Proteins(str(pdb_path), partners)
                mut = get_chains_dict(mutation, protein_cache[pdb].complex)
                inp = completize(mut, ckpt["config"].get("esm"), device=torch_device)
                with torch.no_grad():
                    base_pred, feat = model(*inp, return_features=True)
                mapped.append({"pdb": pdb, "mutation": mutation, "ddg": float(row["ddG"]),
                               "base_pred": float(base_pred.item()), "feature": feat.squeeze().cpu()})
            except Exception as exc:
                unmapped.append({"row": int(idx), "pdb": pdb, "mutation": mutation, "reason": str(exc)})
            if (idx + 1) % 100 == 0:
                print(f"Processed {idx + 1}/{len(df)}; mapped={len(mapped)}")

    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"mapped_samples": mapped, "unmapped_records": unmapped}, out)
    print(f"Saved {len(mapped)} mapped samples and {len(unmapped)} unmapped records to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/preprocessed/available_train_augmented.csv")
    parser.add_argument("--cache", default="data/precomputed_available_train.pt")
    parser.add_argument("--checkpoint", default="ckpt/pre-trained_model.pt")
    parser.add_argument("--structures", default="data/raw")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    build(args.source, args.cache, args.checkpoint, args.structures, args.device)
