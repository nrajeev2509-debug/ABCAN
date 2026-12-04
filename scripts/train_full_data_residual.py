"""Fit the nested-CV-selected residual head on every clean mapped record.

The original abCAN weights are loaded only to obtain frozen features already
stored in the cache. A separate checkpoint is written for the new residual.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train_egn_pipeline import apply_reverse_mutation_augmentation, build_candidate_model, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="scripts/train_available_config.json")
    parser.add_argument("--output", default="ckpt/available_egn_nested_best_model.pt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    cfg = json.loads((project_root / args.config).read_text())
    cache = torch.load(project_root / cfg["data"]["cache_file"], map_location="cpu", weights_only=False)
    samples = cache["mapped_samples"]
    if not samples:
        raise ValueError("Feature cache contains no mapped training samples")

    # The nested grouped-CV search selected this model family and alpha in every
    # outer fold. Hyperparameters match the strongest development-only search.
    candidate = {
        "name": "MLP64_wd01_d02",
        "type": "mlp",
        "hidden_dim": 64,
        "dropout": 0.2,
        "weight_decay": 0.1,
        "lr": 0.0003,
        "epochs": 40,
    }
    alpha = 1.5
    set_seed(args.seed)
    augmented, n_augmented = apply_reverse_mutation_augmentation(samples, -2.0, 2.0)
    features = torch.stack([s["feature"] for s in augmented])
    base = torch.tensor([s["base_pred"] for s in augmented], dtype=torch.float32)
    target = torch.tensor([s["ddg"] for s in augmented], dtype=torch.float32)
    residual_target = target - base

    model = build_candidate_model(candidate, torch.device("cpu"))
    optimizer = optim.AdamW(model.parameters(), lr=candidate["lr"], weight_decay=candidate["weight_decay"])
    criterion = nn.SmoothL1Loss()
    losses = []
    for _ in range(candidate["epochs"]):
        model.train()
        optimizer.zero_grad()
        residual = model(features, base)
        loss = criterion(residual, residual_target)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    model.eval()

    out = project_root / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_type": candidate["type"],
        "candidate_name": candidate["name"],
        "alpha": alpha,
        "state_dict": model.state_dict(),
        "config": candidate,
        "train_samples": len(augmented),
        "original_train_samples": len(samples),
        "reverse_augmented_samples": n_augmented,
        "source_file": cfg["data"]["source_file"],
        "cache_file": cfg["data"]["cache_file"],
        "seed": args.seed,
        "training_loss_last_epoch": losses[-1],
    }
    torch.save(checkpoint, out)
    print(f"Saved full-data residual checkpoint: {out}")
    print(f"Original samples: {len(samples)} | reverse augmented: {n_augmented} | trained samples: {len(augmented)}")
    print(f"Candidate: {candidate['name']} | alpha: {alpha} | final training loss: {losses[-1]:.6f}")


if __name__ == "__main__":
    main()
