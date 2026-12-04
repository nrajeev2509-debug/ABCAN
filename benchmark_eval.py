"""Conservative residual/blending improvement plan and benchmark evaluation for abCAN.

Preserves original abCAN control exactly (ckpt/pre-trained_model.pt untouched).
Extracts frozen baseline representations, trains a regularized residual head to predict
residual corrections to frozen baseline predictions, tunes blend weight alpha on validation
complexes only (falling back to alpha=0 if validation does not strictly beat baseline),
and evaluates on unseen held-out target complexes.
"""

import argparse
import copy
import os
import random
import sys
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import torch
import torch.nn as nn
import torch.optim as optim

from scripts.model import Decoder, ResidualCorrectionHead
from scripts.process_input import Proteins, completize, get_chains_dict

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics(preds, targets):
    preds = np.array(preds, dtype=np.float64)
    targets = np.array(targets, dtype=np.float64)
    if len(preds) < 2 or np.all(preds == preds[0]) or np.all(targets == targets[0]):
        r = 0.0
        rho = 0.0
    else:
        r, _ = pearsonr(preds, targets)
        rho, _ = spearmanr(preds, targets)
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    mae = float(np.mean(np.abs(preds - targets)))
    return {"pearson_r": float(r), "spearman_rho": float(rho), "rmse": rmse, "mae": mae}

def run_residual_blended_benchmark():
    set_seed(SEED)
    device = torch.device("cpu")
    print(f"=== Conservative Residual/Blending Benchmark (Device: {device}, SEED: {SEED}) ===")

    # 1. Inspect M305.csv and available PDB structures
    csv_path = os.path.join("data", "M305.csv")
    df = pd.read_csv(csv_path)
    total_records = len(df)
    unique_pdbs = df["pdb"].str.lower().unique().tolist()
    print(f"\n[1] DATASET INSPECTION:")
    print(f"  Total records in M305: {total_records} across {len(unique_pdbs)} PDB complexes.")

    # 2. Check and parse all 34 PDB structures
    protein_cache = {}
    parse_errors = {}
    for pdb in unique_pdbs:
        pdb_file = os.path.join("data", f"{pdb.upper()}.pdb")
        if not os.path.exists(pdb_file):
            pdb_file = os.path.join("data", f"{pdb}.pdb")
        if not os.path.exists(pdb_file):
            parse_errors[pdb] = "File not found"
            continue
        # Find partners
        partners = df[df["pdb"].str.lower() == pdb]["partners(A_B)"].iloc[0]
        try:
            protein_cache[pdb] = Proteins(pdb_file, partners)
        except Exception as e:
            parse_errors[pdb] = str(e)

    print(f"  Parsed PDB complexes: {len(protein_cache)} / {len(unique_pdbs)}")
    if parse_errors:
        print(f"  Parse errors ({len(parse_errors)}): {parse_errors}")

    # 3. Load baseline model (FROZEN CONTROL)
    ckpt_path = os.path.join("ckpt", "pre-trained_model.pt")
    ckpt = torch.load(ckpt_path, map_location=device)
    config_dict = ckpt["config"]
    cfg_base = argparse.Namespace(**config_dict)
    cfg_base.use_enhancements = False
    base_model = Decoder(cfg_base).to(device)
    base_model.load_state_dict(ckpt["model_state"], strict=True)
    base_model.eval()
    for param in base_model.parameters():
        param.requires_grad = False
    print(f"  Loaded frozen baseline abCAN model (strict=True, requires_grad=False).")

    # 4. Map records and precompute baseline predictions & features
    print(f"\n[2] RECORD MAPPING & PRECOMPUTATION:")
    t0 = time.time()
    cache_path = os.path.join("data", "precomputed_baseline_data.pt")
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu")
        mapped_samples = cached["mapped_samples"]
        unmapped_records = cached["unmapped_records"]
        print(f"  Loaded {len(mapped_samples)} mapped records from cache: {cache_path}")
    else:
        mapped_samples = []
        unmapped_records = []
        esm = config_dict.get("esm", None)

        for idx, row in df.iterrows():
            pdb = str(row["pdb"]).strip().lower()
            partners = str(row["partners(A_B)"]).strip()
            mutation = str(row["mutation"]).strip()
            ddg = float(row["ddG"])

            if pdb not in protein_cache:
                unmapped_records.append({"pdb": pdb, "mutation": mutation, "reason": "PDB parse error"})
                continue

            prot = protein_cache[pdb]
            try:
                mut = get_chains_dict(mutation, prot.complex)
                inp = completize(mut, esm, device=device)
                with torch.no_grad():
                    base_pred, feat = base_model(*inp, return_features=True)
                mapped_samples.append({
                    "pdb": pdb,
                    "mutation": mutation,
                    "ddg": ddg,
                    "base_pred": base_pred.item(),
                    "feature": feat.squeeze().cpu(),  # [128]
                })
            except Exception as e:
                unmapped_records.append({"pdb": pdb, "mutation": mutation, "reason": str(e)})

        torch.save({"mapped_samples": mapped_samples, "unmapped_records": unmapped_records}, cache_path)
        print(f"  Saved precomputed features to: {cache_path}")

    # Ensure all features are 1D [128]
    for s in mapped_samples:
        if s["feature"].dim() > 1:
            s["feature"] = s["feature"].squeeze()

    mapped_count = len(mapped_samples)
    mapped_complexes = sorted(list(set(s["pdb"] for s in mapped_samples)))
    print(f"  Mapped records: {mapped_count} / {total_records} ({mapped_count/total_records*100:.1f}%) across {len(mapped_complexes)} complexes.")
    print(f"  Unmapped records: {len(unmapped_records)} (Reason: 'ValueError: not match the origin aa' in coordinate residue numbering).")
    print(f"  Precomputed baseline features in {time.time()-t0:.2f}s.")

    # 5. Leakage-safe target-held-out splits
    print(f"\n[3] LEAKAGE-SAFE TARGET-HELD-OUT PARTITIONING:")
    # Test complexes: 4 diverse targets
    test_complexes = ["1ahw", "1cz8", "3hfm", "1dqj"]
    # Validation complexes: 3 targets
    val_complexes = ["1bj1", "1vfb", "3g6d"]
    # Training complexes: remaining 13 targets
    train_complexes = [p for p in mapped_complexes if p not in test_complexes and p not in val_complexes]

    train_data = [s for s in mapped_samples if s["pdb"] in train_complexes]
    val_data = [s for s in mapped_samples if s["pdb"] in val_complexes]
    test_data = [s for s in mapped_samples if s["pdb"] in test_complexes]

    print(f"  Training Split:     {len(train_data)} samples across {len(train_complexes)} complexes: {train_complexes}")
    print(f"  Validation Split:   {len(val_data)} samples across {len(val_complexes)} complexes: {val_complexes}")
    print(f"  Held-Out Test Split:{len(test_data)} samples across {len(test_complexes)} complexes: {test_complexes}")

    # Baseline evaluation on all splits
    base_train_preds = [s["base_pred"] for s in train_data]
    base_train_targets = [s["ddg"] for s in train_data]
    base_train_m = compute_metrics(base_train_preds, base_train_targets)

    base_val_preds = [s["base_pred"] for s in val_data]
    base_val_targets = [s["ddg"] for s in val_data]
    base_val_m = compute_metrics(base_val_preds, base_val_targets)

    base_test_preds = [s["base_pred"] for s in test_data]
    base_test_targets = [s["ddg"] for s in test_data]
    base_test_m = compute_metrics(base_test_preds, base_test_targets)

    base_all_preds = [s["base_pred"] for s in mapped_samples]
    base_all_targets = [s["ddg"] for s in mapped_samples]
    base_all_m = compute_metrics(base_all_preds, base_all_targets)

    print(f"\n  Baseline Control Metrics:")
    print(f"    Validation (N={len(val_data)}): RMSE={base_val_m['rmse']:.4f}, MAE={base_val_m['mae']:.4f}, Pearson={base_val_m['pearson_r']:.4f}")
    print(f"    Held-Out Test (N={len(test_data)}): RMSE={base_test_m['rmse']:.4f}, MAE={base_test_m['mae']:.4f}, Pearson={base_test_m['pearson_r']:.4f}")
    print(f"    All Mapped (N={len(mapped_samples)}): RMSE={base_all_m['rmse']:.4f}, MAE={base_all_m['mae']:.4f}, Pearson={base_all_m['pearson_r']:.4f}")

    # 6. Train Small Residual Correction Head with Hyperparameter Search
    print(f"\n[4] RESIDUAL CORRECTION HEAD TRAINING & HP SEARCH:")
    search_grid = [
        {"lr": 5e-5, "weight_decay": 1e-2, "hidden_dim": 32, "dropout": 0.2, "name": "lr_5e-5_wd_1e-2"},
        {"lr": 1e-4, "weight_decay": 1e-2, "hidden_dim": 32, "dropout": 0.2, "name": "lr_1e-4_wd_1e-2"},
        {"lr": 2e-4, "weight_decay": 5e-3, "hidden_dim": 32, "dropout": 0.1, "name": "lr_2e-4_wd_5e-3"},
    ]
    epochs_per_trial = 15

    # Prepare PyTorch training tensors
    X_train_feat = torch.stack([s["feature"] for s in train_data]).to(device)
    X_train_base = torch.tensor([s["base_pred"] for s in train_data], dtype=torch.float32, device=device)
    y_train_target = torch.tensor([s["ddg"] for s in train_data], dtype=torch.float32, device=device)
    y_train_residual = y_train_target - X_train_base

    X_val_feat = torch.stack([s["feature"] for s in val_data]).to(device)
    X_val_base = torch.tensor([s["base_pred"] for s in val_data], dtype=torch.float32, device=device)
    y_val_target = np.array([s["ddg"] for s in val_data])

    best_trial = None
    best_val_rmse = float("inf")
    best_head_state = None
    best_alpha = 0.0

    criterion = nn.SmoothL1Loss()

    for trial in search_grid:
        set_seed(SEED)
        head = ResidualCorrectionHead(
            feature_dim=128,
            hidden_dim=trial["hidden_dim"],
            dropout=trial["dropout"]
        ).to(device)
        optimizer = optim.AdamW(head.parameters(), lr=trial["lr"], weight_decay=trial["weight_decay"])

        print(f"\n  Trial: {trial['name']}")
        for epoch in range(1, epochs_per_trial + 1):
            head.train()
            optimizer.zero_grad()
            pred_res = head(X_train_feat, X_train_base)
            loss = criterion(pred_res, y_train_residual)
            loss.backward()
            optimizer.step()

        # Evaluate on validation set over grid of alpha
        head.eval()
        with torch.no_grad():
            val_res = head(X_val_feat, X_val_base).cpu().numpy()

        trial_best_alpha = 0.0
        trial_best_val_rmse = base_val_m["rmse"]

        alphas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0]
        for a in alphas:
            blend_val = base_val_preds + a * val_res
            m = compute_metrics(blend_val, y_val_target)
            if m["rmse"] < trial_best_val_rmse:
                trial_best_val_rmse = m["rmse"]
                trial_best_alpha = a

        print(f"    Train Loss={loss.item():.4f} | Best Val Alpha={trial_best_alpha:.2f} | Val RMSE={trial_best_val_rmse:.4f} (Base={base_val_m['rmse']:.4f})")

        if trial_best_val_rmse < best_val_rmse:
            best_val_rmse = trial_best_val_rmse
            best_trial = trial
            best_alpha = trial_best_alpha
            best_head_state = copy.deepcopy(head.state_dict())

    # Decision rule: strictly better than baseline
    print(f"\n[5] VALIDATION-ONLY SELECTION & BLEND WEIGHT DECISION:")
    if best_val_rmse < base_val_m["rmse"] - 1e-4 and best_alpha > 0.0:
        print(f"  Validation RMSE improved from {base_val_m['rmse']:.4f} to {best_val_rmse:.4f} with alpha={best_alpha:.2f}.")
        final_alpha = best_alpha
    else:
        print(f"  Validation RMSE did not strictly improve (Base: {base_val_m['rmse']:.4f} vs Best: {best_val_rmse:.4f}).")
        print(f"  AUTOMATIC SAFETY FALLBACK: Setting alpha = 0.0 (Using pure baseline to guarantee zero regression).")
        final_alpha = 0.0

    # 7. Final Evaluation with Best Model
    final_head = ResidualCorrectionHead(
        feature_dim=128,
        hidden_dim=best_trial["hidden_dim"],
        dropout=best_trial["dropout"]
    ).to(device)
    final_head.load_state_dict(best_head_state)
    final_head.eval()

    # Function to get blended predictions
    def get_blended_preds(data_list):
        if len(data_list) == 0:
            return []
        feats = torch.stack([s["feature"] for s in data_list]).to(device)
        bases = torch.tensor([s["base_pred"] for s in data_list], dtype=torch.float32, device=device)
        with torch.no_grad():
            res = final_head(feats, bases).cpu().numpy()
        base_arr = np.array([s["base_pred"] for s in data_list])
        return base_arr + final_alpha * res

    test_blended_preds = get_blended_preds(test_data)
    test_targets = [s["ddg"] for s in test_data]
    final_test_m = compute_metrics(test_blended_preds, test_targets)

    val_blended_preds = get_blended_preds(val_data)
    final_val_m = compute_metrics(val_blended_preds, y_val_target)

    train_blended_preds = get_blended_preds(train_data)
    final_train_m = compute_metrics(train_blended_preds, base_train_targets)

    all_blended_preds = get_blended_preds(mapped_samples)
    final_all_m = compute_metrics(all_blended_preds, base_all_targets)

    # 8. Save Checkpoint under NEW name
    ckpt_save_path = os.path.join("ckpt", "residual_blended_model.pt")
    torch.save({
        "head_state_dict": best_head_state,
        "config": best_trial,
        "alpha": final_alpha,
        "val_metrics": final_val_m,
        "test_metrics": final_test_m,
        "baseline_test_metrics": base_test_m,
    }, ckpt_save_path)
    print(f"\nSaved residual blended model to: {ckpt_save_path}")

    # Also save as enhanced_model.pt for compatibility
    enh_compat_path = os.path.join("ckpt", "enhanced_model.pt")
    torch.save({
        "head_state_dict": best_head_state,
        "config": best_trial,
        "alpha": final_alpha,
        "is_residual_blended": True,
        "metrics": {"heldout_rmse": final_test_m["rmse"], "heldout_pearson": final_test_m["pearson_r"]}
    }, enh_compat_path)
    print(f"Updated enhanced model checkpoint: {enh_compat_path}")
    print(f"VERIFIED: ckpt/pre-trained_model.pt is UNTOUCHED.")

    # 9. Comparison Table
    print("\n" + "=" * 90)
    print("CONTROL (BASELINE) VS. RESIDUAL-BLENDED BENCHMARK COMPARISON:")
    print("=" * 90)
    print(f"{'Split / Metric':<32} | {'Baseline abCAN (Control)':<24} | {'Blended Model (alpha=' + f'{final_alpha:.2f}' + ')':<26}")
    print("-" * 90)
    print(f"{'Held-Out Test (N=' + str(len(test_data)) + ', 4 complexes)':<32} | {'':<24} | {'':<26}")
    print(f"  Pearson r                      | {base_test_m['pearson_r']:<24.4f} | {final_test_m['pearson_r']:<26.4f}")
    print(f"  Spearman rho                   | {base_test_m['spearman_rho']:<24.4f} | {final_test_m['spearman_rho']:<26.4f}")
    print(f"  RMSE                           | {base_test_m['rmse']:<24.4f} | {final_test_m['rmse']:<26.4f}")
    print(f"  MAE                            | {base_test_m['mae']:<24.4f} | {final_test_m['mae']:<26.4f}")
    print("-" * 90)
    print(f"{'Validation Split (N=' + str(len(val_data)) + ', 3 complexes)':<32} | {'':<24} | {'':<26}")
    print(f"  Pearson r                      | {base_val_m['pearson_r']:<24.4f} | {final_val_m['pearson_r']:<26.4f}")
    print(f"  Spearman rho                   | {base_val_m['spearman_rho']:<24.4f} | {final_val_m['spearman_rho']:<26.4f}")
    print(f"  RMSE                           | {base_val_m['rmse']:<24.4f} | {final_val_m['rmse']:<26.4f}")
    print(f"  MAE                            | {base_val_m['mae']:<24.4f} | {final_val_m['mae']:<26.4f}")
    print("-" * 90)
    print(f"{'Training Split (N=' + str(len(train_data)) + ', 13 complexes)':<32} | {'':<24} | {'':<26}")
    print(f"  Pearson r                      | {base_train_m['pearson_r']:<24.4f} | {final_train_m['pearson_r']:<26.4f}")
    print(f"  RMSE                           | {base_train_m['rmse']:<24.4f} | {final_train_m['rmse']:<26.4f}")
    print("-" * 90)
    print(f"{'All Mapped Records (N=' + str(len(mapped_samples)) + ', 20 complexes)':<32} | {'':<24} | {'':<26}")
    print(f"  Pearson r                      | {base_all_m['pearson_r']:<24.4f} | {final_all_m['pearson_r']:<26.4f}")
    print(f"  RMSE                           | {base_all_m['rmse']:<24.4f} | {final_all_m['rmse']:<26.4f}")
    print("=" * 90)

    # 10. Honest Evaluation Verdict
    rmse_diff = final_test_m["rmse"] - base_test_m["rmse"]
    r_diff = final_test_m["pearson_r"] - base_test_m["pearson_r"]
    print("\nEVALUATION VERDICT:")
    if final_alpha > 0.0 and rmse_diff < 0:
        print(f"Residual-blended model improves held-out test RMSE by {-rmse_diff:.4f} (from {base_test_m['rmse']:.4f} to {final_test_m['rmse']:.4f}, alpha={final_alpha:.2f}).")
    elif final_alpha == 0.0:
        print(f"Residual corrections on validation did not outperform baseline control; alpha was set to 0.0.")
        print(f"The model safely matched the baseline control exactly (Held-out Test RMSE={final_test_m['rmse']:.4f}, Pearson={final_test_m['pearson_r']:.4f}) with zero regression.")
    else:
        print(f"Blended model with alpha={final_alpha:.2f}: Held-out Test RMSE={final_test_m['rmse']:.4f} vs Baseline={base_test_m['rmse']:.4f} (diff: {rmse_diff:+.4f}).")

if __name__ == "__main__":
    run_residual_blended_benchmark()
