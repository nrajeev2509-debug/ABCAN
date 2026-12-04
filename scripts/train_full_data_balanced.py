"""Select and fit a final head with grouped OOF correlation safeguards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from scripts.nested_abcan_cv_balanced import fit_head, folds_by_group, metric, seed_all
from scripts.train_egn_pipeline import apply_reverse_mutation_augmentation, build_candidate_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=r"C:\Users\Rajeev\Desktop\ABCANNnn")
    parser.add_argument("--output", default="ckpt/available_egn_balanced_best_model.pt")
    parser.add_argument("--report", default="data/abcan_balanced_final_manifest.json")
    args = parser.parse_args()
    project = Path(args.project)
    sys.path.insert(0, str(project))
    config = json.loads((project / "scripts/train_available_search_config.json").read_text())
    cache = torch.load(project / config["data"]["cache_file"], map_location="cpu", weights_only=False)
    samples = cache["mapped_samples"]
    candidates = config["training"]["candidates"]
    alphas = config["training"]["alpha_grid"]
    folds = folds_by_group(samples, 5, seed=755)
    baseline = metric([s["base_pred"] for s in samples], [s["ddg"] for s in samples])
    choices = []

    for ci, candidate in enumerate(candidates):
        oof_residual = np.full(len(samples), np.nan)
        base_fold_rmse, model_fold_rmse = [], {alpha: [] for alpha in alphas}
        for fi, val_groups in enumerate(folds):
            val_set = set(val_groups)
            train = [s for s in samples if str(s["pdb"]).lower() not in val_set]
            val_idx = [i for i, s in enumerate(samples) if str(s["pdb"]).lower() in val_set]
            val = [samples[i] for i in val_idx]
            oof_residual[val_idx] = fit_head(train, val, candidate, seed=8800 + ci*100 + fi)
            b = np.array([s["base_pred"] for s in val], dtype=float)
            y = np.array([s["ddg"] for s in val], dtype=float)
            base_fold_rmse.append(float(np.sqrt(np.mean((b-y)**2))) )
            for alpha in alphas:
                model_fold_rmse[alpha].append(float(np.sqrt(np.mean((b+alpha*oof_residual[val_idx]-y)**2))))

        base = np.array([s["base_pred"] for s in samples], dtype=float)
        y = np.array([s["ddg"] for s in samples], dtype=float)
        for alpha in alphas:
            if alpha <= 0:
                continue
            pred = base + alpha*oof_residual
            metrics = metric(pred, y)
            better_folds = sum(model_fold_rmse[alpha][i] < base_fold_rmse[i] for i in range(5))
            guarded = (metrics["pearson"] >= baseline["pearson"] - 0.01 and
                       metrics["spearman"] >= baseline["spearman"] - 0.01)
            if guarded and better_folds >= 3 and metrics["rmse"] < baseline["rmse"]:
                choices.append((metrics["rmse"], candidate, alpha, metrics, better_folds))
        print(f"Completed grouped OOF candidate {ci+1}/{len(candidates)}: {candidate['name']}", flush=True)

    if not choices:
        raise RuntimeError("No candidate met the RMSE and correlation safeguards; frozen baseline remains preferred.")
    choices.sort(key=lambda item: item[0])
    _, selected, alpha, oof_metrics, better_folds = choices[0]

    augmented, n_aug = apply_reverse_mutation_augmentation(samples, -2.0, 2.0)
    seed_all(42)
    features = torch.stack([s["feature"] for s in augmented])
    base_aug = torch.tensor([s["base_pred"] for s in augmented], dtype=torch.float32)
    target = torch.tensor([s["ddg"] for s in augmented], dtype=torch.float32)
    model = build_candidate_model(selected, "cpu")
    optimizer = optim.AdamW(model.parameters(), lr=selected["lr"], weight_decay=selected["weight_decay"])
    criterion = nn.SmoothL1Loss()
    for _ in range(selected["epochs"]):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(features, base_aug), target-base_aug)
        loss.backward()
        optimizer.step()
    model.eval()

    checkpoint = {
        "model_type": selected["type"], "candidate_name": selected["name"],
        "alpha": alpha, "state_dict": model.state_dict(), "config": selected,
        "train_samples": len(augmented), "original_train_samples": len(samples),
        "reverse_augmented_samples": n_aug,
        "source_file": config["data"]["source_file"],
        "cache_file": config["data"]["cache_file"], "seed": 42,
        "selection": "5-fold PDB-grouped OOF; RMSE improvement, Pearson/Spearman within 0.01 of baseline, >=3/5 folds lower RMSE",
        "oof_metrics": oof_metrics,
    }
    output_path = project / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    report = {
        "checkpoint": args.output, "baseline_oof_metrics": baseline,
        "selected_candidate": selected, "alpha": alpha,
        "selected_oof_metrics": oof_metrics, "inner_folds_improved": better_folds,
        "records": len(samples), "complexes": len({str(s['pdb']).lower() for s in samples}),
        "reverse_augmented_records": n_aug,
        "selection_rule": checkpoint["selection"],
        "warning": "The OOF metrics are for development/model selection, not an independent final test. Use the precomputed nested grouped CV and M305 benchmark for unbiased performance claims.",
    }
    report_path = project / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved checkpoint: {output_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
