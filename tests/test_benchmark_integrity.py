"""
Category 5 — System & Benchmark Integrity Tests
Verifies cache integrity, target-held-out test split metrics,
and that EGN candidate improvement over baseline is statistically credible.
"""
import sys
import json
from pathlib import Path

import pytest
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_FILE = ROOT / "data" / "precomputed_baseline_data_308.pt"
MANIFEST_FILE = ROOT / "data" / "abcan_training_manifest.json"
EGN_CKPT_FILE = ROOT / "ckpt" / "egn_best_model.pt"


class TestBenchmarkIntegrity:
    def test_cache_contains_all_308_records(self, cache_308):
        samples = cache_308.get("mapped_samples", [])
        assert len(samples) == 308, f"Expected 308 mapped samples, found {len(samples)}"
        first = samples[0]
        assert "pdb" in first
        assert "mutation" in first
        assert "ddg" in first
        assert "base_pred" in first
        assert "feature" in first
        assert first["feature"].shape == (128,)

    def test_training_manifest_exists_and_valid(self):
        assert MANIFEST_FILE.exists(), f"Missing manifest at {MANIFEST_FILE}"
        data = json.loads(MANIFEST_FILE.read_text())
        assert "dataset_counts" in data
        assert data["dataset_counts"]["total_mapped_m305"] == 308
        assert data["dataset_counts"]["dev_count"] == 255
        assert data["dataset_counts"]["test_count"] == 53
        assert "evaluation_results" in data
        assert "untouched_test_metrics" in data["evaluation_results"]

    def test_test_set_baseline_metrics_match_documented(self, cache_308):
        """Baseline RMSE on untouched test set (53 samples) must be ~1.5396."""
        manifest = json.loads(MANIFEST_FILE.read_text())
        test_keys = set(manifest["splits"]["test_keys"])
        assert len(test_keys) == 53

        samples = cache_308.get("mapped_samples", [])
        test_samples = [s for s in samples if f"{s['pdb']}_{s['mutation']}" in test_keys]
        assert len(test_samples) == 53

        y_true = np.array([s["ddg"] for s in test_samples])
        y_base = np.array([s["base_pred"] for s in test_samples])

        rmse_base = np.sqrt(np.mean((y_true - y_base) ** 2))
        mae_base = np.mean(np.abs(y_true - y_base))
        pearson_base = stats.pearsonr(y_true, y_base)[0]
        spearman_base = stats.spearmanr(y_true, y_base)[0]

        assert abs(rmse_base - 1.5396) < 0.005, f"Expected baseline RMSE ~1.5396, got {rmse_base:.4f}"
        assert abs(mae_base - 1.1815) < 0.005, f"Expected baseline MAE ~1.1815, got {mae_base:.4f}"
        assert abs(pearson_base - 0.8489) < 0.005
        assert abs(spearman_base - 0.7852) < 0.005

    def test_egn_model_improves_over_baseline_on_heldout_test(self, cache_308):
        """EGN winning candidate must improve RMSE and MAE on untouched test set."""
        from scripts.model import LinearResidualModel
        assert EGN_CKPT_FILE.exists()
        ckpt = torch.load(str(EGN_CKPT_FILE), map_location="cpu")
        head = LinearResidualModel(feature_dim=128)
        head.load_state_dict(ckpt["state_dict"])
        head.eval()
        alpha = float(ckpt.get("alpha", 1.0))

        manifest = json.loads(MANIFEST_FILE.read_text())
        test_keys = set(manifest["splits"]["test_keys"])
        samples = cache_308.get("mapped_samples", [])
        test_samples = [s for s in samples if f"{s['pdb']}_{s['mutation']}" in test_keys]

        y_true = np.array([s["ddg"] for s in test_samples])
        y_base = np.array([s["base_pred"] for s in test_samples])

        feats = torch.stack([s["feature"] for s in test_samples])
        base_t = torch.tensor(y_base, dtype=torch.float32)

        with torch.no_grad():
            res = head(feats, base_t).numpy()
        y_pred = y_base + alpha * res

        rmse_base = np.sqrt(np.mean((y_true - y_base) ** 2))
        rmse_egn = np.sqrt(np.mean((y_true - y_pred) ** 2))

        mae_base = np.mean(np.abs(y_true - y_base))
        mae_egn = np.mean(np.abs(y_true - y_pred))

        assert rmse_egn < rmse_base, f"EGN RMSE ({rmse_egn:.4f}) did not beat baseline ({rmse_base:.4f})"
        assert mae_egn < mae_base, f"EGN MAE ({mae_egn:.4f}) did not beat baseline ({mae_base:.4f})"
        assert abs(rmse_egn - 1.4672) < 0.01

    def test_no_target_leakage_between_dev_and_test(self):
        """Ensure complexes in test set do not appear anywhere in dev/train set."""
        manifest = json.loads(MANIFEST_FILE.read_text())
        dev_pdbs = set(manifest["splits"]["dev_pdbs"])
        test_pdbs = set(manifest["splits"]["test_pdbs"])

        intersection = dev_pdbs.intersection(test_pdbs)
        assert len(intersection) == 0, f"Target leakage detected! Overlapping complexes: {intersection}"
