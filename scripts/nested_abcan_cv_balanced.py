"""Nested, target-grouped CV for a frozen abCAN baseline and residual models.

The outer complexes are never used for candidate or blend-weight selection.
Candidate selection uses inner-OOF RMSE with correlation non-inferiority guards.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def folds_by_group(samples, n_folds=5, seed=42):
    group_counts = {}
    for s in samples:
        group_counts.setdefault(str(s["pdb"]).lower(), 0)
        group_counts[str(s["pdb"]).lower()] += 1
    groups = list(group_counts)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda p: group_counts[p], reverse=True)
    folds, loads = [[] for _ in range(n_folds)], [0] * n_folds
    for p in groups:
        i = min(range(n_folds), key=lambda x: (loads[x], x))
        folds[i].append(p)
        loads[i] += group_counts[p]
    return folds


def metric(pred, y):
    from scipy.stats import pearsonr, spearmanr
    pred, y = np.asarray(pred), np.asarray(y)
    return {
        "rmse": float(np.sqrt(np.mean((pred-y)**2))),
        "mae": float(np.mean(np.abs(pred-y))),
        "pearson": float(pearsonr(pred, y)[0]),
        "spearman": float(spearmanr(pred, y)[0]),
    }


def fit_head(train, val, candidate, device="cpu", seed=42):
    from scripts.train_egn_pipeline import (
        apply_reverse_mutation_augmentation, build_candidate_model,
    )
    seed_all(seed)
    aug, _ = apply_reverse_mutation_augmentation(train, -2.0, 2.0)
    xf = torch.stack([s["feature"] for s in aug]).to(device)
    xb = torch.tensor([s["base_pred"] for s in aug], dtype=torch.float32, device=device)
    yr = torch.tensor([s["ddg"] for s in aug], dtype=torch.float32, device=device) - xb
    vf = torch.stack([s["feature"] for s in val]).to(device)
    vb = torch.tensor([s["base_pred"] for s in val], dtype=torch.float32, device=device)
    vy = torch.tensor([s["ddg"] for s in val], dtype=torch.float32, device=device) - vb
    model = build_candidate_model(candidate, device)
    opt = optim.AdamW(model.parameters(), lr=candidate["lr"], weight_decay=candidate["weight_decay"])
    loss_fn = nn.SmoothL1Loss()
    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(candidate["epochs"]):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(xf, xb), yr)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(vf, vb), vy).item()
        if vl < best_loss:
            best_loss, stale = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 7:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        residual = model(vf, vb).detach().cpu().numpy()
    return residual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=r"C:\Users\Rajeev\Desktop\ABCANNnn")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--output", default="data/nested_cv_abcan_results.json")
    args = parser.parse_args()
    project = Path(args.project)
    sys.path.insert(0, str(project))
    cfg = json.loads((project / "scripts/train_available_search_config.json").read_text())
    cache = torch.load(project / cfg["data"]["cache_file"], map_location="cpu", weights_only=False)
    samples = cache["mapped_samples"]
    candidates = cfg["training"]["candidates"]
    alphas = cfg["training"]["alpha_grid"]
    outer = folds_by_group(samples, args.outer_folds, seed=401)

    y_all = np.array([s["ddg"] for s in samples], dtype=float)
    base_all = np.array([s["base_pred"] for s in samples], dtype=float)
    enh_oof = np.full(len(samples), np.nan)
    fold_reports = []
    index_by_group = {}
    for i, s in enumerate(samples):
        index_by_group.setdefault(str(s["pdb"]).lower(), []).append(i)

    for outer_i, test_groups in enumerate(outer):
        test_group_set = set(test_groups)
        test_idx = [i for i, s in enumerate(samples) if str(s["pdb"]).lower() in test_group_set]
        dev = [s for s in samples if str(s["pdb"]).lower() not in test_group_set]
        dev_groups = sorted({str(s["pdb"]).lower() for s in dev})
        inner = folds_by_group(dev, n_folds=5, seed=500 + outer_i)
        dev_base = np.array([s["base_pred"] for s in dev], dtype=float)
        dev_y = np.array([s["ddg"] for s in dev], dtype=float)
        dev_group = [str(s["pdb"]).lower() for s in dev]
        selected = (None, 0.0, float(np.sqrt(np.mean((dev_base-dev_y)**2))), None)

        for c_idx, cand in enumerate(candidates):
            oof_resid = np.full(len(dev), np.nan)
            fold_base_rmse, fold_model_rmse = [], {a: [] for a in alphas}
            for inner_i, val_groups in enumerate(inner):
                val_set = set(val_groups)
                tr = [s for s in dev if str(s["pdb"]).lower() not in val_set]
                va_idx = [j for j, g in enumerate(dev_group) if g in val_set]
                va = [dev[j] for j in va_idx]
                resid = fit_head(tr, va, cand, seed=600 + 100*outer_i + 10*inner_i + c_idx)
                oof_resid[va_idx] = resid
                vb = np.array([s["base_pred"] for s in va], dtype=float)
                vy = np.array([s["ddg"] for s in va], dtype=float)
                fold_base_rmse.append(float(np.sqrt(np.mean((vb-vy)**2))))
                for a in alphas:
                    fold_model_rmse[a].append(float(np.sqrt(np.mean((vb+a*resid-vy)**2))))

            cand_alpha, cand_rmse, cand_metrics = 0.0, float(np.sqrt(np.mean((dev_base-dev_y)**2))), None
            for a in alphas:
                if a <= 0:
                    continue
                candidate_pred = dev_base + a*oof_resid
                val = float(np.sqrt(np.mean((candidate_pred-dev_y)**2)))
                improved_folds = sum(fold_model_rmse[a][k] < fold_base_rmse[k] for k in range(5))
                candidate_metrics = metric(candidate_pred, dev_y)
                baseline_metrics = metric(dev_base, dev_y)
                correlation_ok = (
                    candidate_metrics["pearson"] >= baseline_metrics["pearson"] - 0.01 and
                    candidate_metrics["spearman"] >= baseline_metrics["spearman"] - 0.01
                )
                if val < cand_rmse and improved_folds >= 3 and correlation_ok:
                    cand_alpha, cand_rmse, cand_metrics = a, val, candidate_metrics
            if cand_rmse < selected[2]:
                selected = (cand, cand_alpha, cand_rmse, cand_metrics)

        candidate, alpha, cv_rmse, selected_inner_metrics = selected
        # Refit the selected head on all outer-development complexes.
        xt = torch.stack([samples[i]["feature"] for i in test_idx])
        bt = torch.tensor([samples[i]["base_pred"] for i in test_idx], dtype=torch.float32)
        if candidate is None or alpha == 0.0:
            enh_oof[test_idx] = bt.numpy()
        else:
            from scripts.train_egn_pipeline import apply_reverse_mutation_augmentation, build_candidate_model
            aug, _ = apply_reverse_mutation_augmentation(dev, -2.0, 2.0)
            seed_all(900 + outer_i)
            xf = torch.stack([s["feature"] for s in aug])
            xb = torch.tensor([s["base_pred"] for s in aug], dtype=torch.float32)
            yr = torch.tensor([s["ddg"] for s in aug], dtype=torch.float32) - xb
            model = build_candidate_model(candidate, "cpu")
            opt = optim.AdamW(model.parameters(), lr=candidate["lr"], weight_decay=candidate["weight_decay"])
            loss_fn = nn.SmoothL1Loss()
            for _ in range(candidate["epochs"]):
                model.train(); opt.zero_grad()
                loss = loss_fn(model(xf, xb), yr); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                rr = model(xt, bt).numpy()
            enh_oof[test_idx] = bt.numpy() + alpha*rr
        fold_base_metrics = metric(base_all[test_idx], y_all[test_idx])
        fold_model_metrics = metric(enh_oof[test_idx], y_all[test_idx])
        fold_reports.append({
            "fold": outer_i+1,
            "test_records": len(test_idx),
            "test_complexes": len(test_groups),
            "selected": candidate["name"] if candidate is not None else "frozen_baseline",
            "alpha": alpha,
            "inner_oof_rmse": cv_rmse,
            "inner_oof_metrics": selected_inner_metrics or metric(dev_base, dev_y),
            "outer_baseline_metrics": fold_base_metrics,
            "outer_model_metrics": fold_model_metrics,
        })
        winner = candidate["name"] if candidate is not None else "frozen_baseline"
        print(f"Outer {outer_i+1}/{args.outer_folds}: n={len(test_idx)}, winner={winner}, alpha={alpha:g}, inner OOF RMSE={cv_rmse:.4f}", flush=True)

    result = {
        "outer_folds": fold_reports,
        "n": len(samples),
        "complexes": len(index_by_group),
        "baseline": metric(base_all, y_all),
        "nested_model": metric(enh_oof, y_all),
    }
    result["rmse_gain_percent"] = 100*(result["baseline"]["rmse"]-result["nested_model"]["rmse"])/result["baseline"]["rmse"]
    result["mae_gain_percent"] = 100*(result["baseline"]["mae"]-result["nested_model"]["mae"])/result["baseline"]["mae"]

    # Paired cluster bootstrap: resample complexes, retaining all their rows.
    rng = np.random.default_rng(20261202)
    groups = list(index_by_group)
    deltas = []
    for _ in range(5000):
        chosen = rng.choice(groups, size=len(groups), replace=True)
        idx = np.concatenate([index_by_group[g] for g in chosen])
        b_rmse = np.sqrt(np.mean((base_all[idx]-y_all[idx])**2))
        e_rmse = np.sqrt(np.mean((enh_oof[idx]-y_all[idx])**2))
        deltas.append(e_rmse-b_rmse)
    result["cluster_bootstrap_delta_rmse_95_ci"] = [float(x) for x in np.percentile(deltas,[2.5,97.5])]
    result["cluster_bootstrap_probability_rmse_improved"] = float(np.mean(np.asarray(deltas)<0))
    result["evaluation_design"] = {
        "scheme": "nested target-grouped cross-validation with inner OOF correlation guard",
        "outer_folds": args.outer_folds,
        "inner_folds": 5,
        "checkpoint": "ckpt/pre-trained_model.pt (frozen baseline) plus selected residual head",
        "selection": "candidate and alpha chosen only inside each outer training partition; acceptance requires inner OOF RMSE improvement, Pearson and Spearman no more than 0.01 below baseline, and at least 3/5 inner folds improving RMSE",
        "bootstrap_unit": "PDB complex",
        "seed": 42,
    }
    result_path = project / args.output
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved report: {result_path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
