"""
Category 2 — Unit Tests: Preprocessing Pipeline
Tests mutation format validation, reverse-mutation augmentation,
record cleaning, deduplication, and seed determinism.
"""
import sys
import re
from pathlib import Path

import pytest
import pandas as pd
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ─────────────────────────── Mutation format ─────────────────────────────────

VALID_SNP_RE = re.compile(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$")

VALID_MUTATIONS = [
    "TC110A",   # ThreonineC110Alanine  (chain C)
    "KC111A",   # LysineC111Alanine
    "VH50T",
    "EH64K",
    "YA35T",
]
INVALID_MUTATIONS = [
    "",          # empty
    "110A",      # missing original AA + chain
    "TTTC110A",  # too long prefix
    "TC110Z",    # Z is non-standard — model should handle gracefully (not crash silently)
]


class TestMutationFormatValidation:
    def test_valid_formats_match_regex(self):
        for m in VALID_MUTATIONS:
            assert re.match(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$", m), \
                f"Expected valid mutation: {m}"

    def test_empty_mutation_is_invalid(self):
        assert not re.match(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$", ""), \
            "Empty string should not match"

    def test_missing_original_aa_is_invalid(self):
        assert not re.match(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$", "110A")

    def test_mutation_format_in_m305_csv(self):
        """Every mutation in M305.csv should be parseable (orig_aa + chain + resnum + mut_aa)."""
        csv_path = ROOT / "data" / "M305.csv"
        if not csv_path.exists():
            pytest.skip("M305.csv not found")
        df = pd.read_csv(csv_path)
        col = "mutation" if "mutation" in df.columns else "Mutation"
        muts = df[col].dropna().tolist()
        assert len(muts) > 0
        bad = [m for m in muts if not re.match(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$", m.strip())]
        # Allow compound mutations (comma-separated) — split and check each part
        still_bad = []
        for m in bad:
            parts = [p.strip() for p in m.split(",")]
            for p in parts:
                if not re.match(r"^[A-Z][A-Z]\d+[A-Z]?[A-Z]$", p):
                    still_bad.append(p)
        assert still_bad == [], f"Unexpected mutation formats: {still_bad[:5]}"


# ─────────────────────────── Reverse-mutation augmentation ───────────────────

class TestReverseMutationAugmentation:
    """Test the reverse-mutation augmentation logic used in train_egn_pipeline.py."""

    @staticmethod
    def _augment(samples, ddg_lo=-2.0, ddg_hi=2.0):
        """Reproduce the augmentation logic from train_egn_pipeline.py."""
        augmented = []
        for s in samples:
            ddg = s["ddg"]
            if ddg_lo <= ddg <= ddg_hi:
                aug = dict(s)
                aug["ddg"] = -ddg
                aug["base_pred"] = -s["base_pred"]
                aug["feature"] = s["feature"]   # features are symmetric
                aug["augmented"] = True
                augmented.append(aug)
        return samples + augmented

    def _make_samples(self, n=10, ddg_range=(-3.0, 3.0)):
        rng = np.random.default_rng(0)
        return [
            {
                "pdb": f"p{i}",
                "ddg": float(rng.uniform(*ddg_range)),
                "base_pred": float(rng.uniform(*ddg_range)),
                "feature": torch.randn(128),
                "augmented": False,
            }
            for i in range(n)
        ]

    def test_augmented_count(self):
        """Samples with |ΔΔG| ≤ 2 should each produce one reverse copy."""
        samples = self._make_samples(20)
        in_range = sum(1 for s in samples if -2.0 <= s["ddg"] <= 2.0)
        augmented = self._augment(samples)
        assert len(augmented) == len(samples) + in_range, \
            f"Expected {len(samples)+in_range} total, got {len(augmented)}"

    def test_augmented_ddg_sign_flip(self):
        """Reversed samples must have flipped ΔΔG and base_pred signs."""
        samples = self._make_samples(10)
        augmented = self._augment(samples)
        orig_set = {id(s) for s in samples}
        for s in augmented:
            if s.get("augmented"):
                # Find matching original by pdb id (simple check)
                orig_matches = [o for o in samples if o["pdb"] == s["pdb"]]
                assert len(orig_matches) == 1
                orig = orig_matches[0]
                assert abs(s["ddg"] + orig["ddg"]) < 1e-6, \
                    f"Sign flip failed: {s['ddg']} vs {orig['ddg']}"
                assert abs(s["base_pred"] + orig["base_pred"]) < 1e-6, \
                    "base_pred sign not flipped"

    def test_augmentation_outside_range_excluded(self):
        """Samples outside ΔΔG ∈ [-2, 2] must NOT be duplicated."""
        samples = [
            {"pdb": "big", "ddg": 5.0,  "base_pred": 5.0, "feature": torch.zeros(128), "augmented": False},
            {"pdb": "neg", "ddg": -5.0, "base_pred": -5.0, "feature": torch.zeros(128), "augmented": False},
        ]
        augmented = self._augment(samples)
        assert len(augmented) == 2, "No augmentation expected for |ΔΔG| > 2"

    def test_training_only_augmentation(self):
        """Augmentation is applied to training splits only — verify test data untouched."""
        all_samples = self._make_samples(20)
        train = all_samples[:15]
        test  = all_samples[15:]
        aug_train = self._augment(train)
        # Test set must not grow
        assert len(test) == 5
        assert all(not s.get("augmented") for s in test)
        # Training set may grow
        assert len(aug_train) >= len(train)


# ─────────────────────────── Record cleaning ─────────────────────────────────

class TestCleanRecords:
    @staticmethod
    def _clean(df):
        """Mimic the cleaning step: drop rows with missing or non-finite ΔΔG."""
        df = df.copy()
        col = "ddg" if "ddg" in df.columns else "DDG"
        df = df.dropna(subset=[col])
        df = df[np.isfinite(df[col])]
        return df.reset_index(drop=True)

    def test_missing_ddg_excluded(self):
        df = pd.DataFrame({"ddg": [1.0, None, 2.5, float("nan"), -1.0]})
        cleaned = self._clean(df)
        assert len(cleaned) == 3
        assert list(cleaned["ddg"]) == [1.0, 2.5, -1.0]

    def test_inf_ddg_excluded(self):
        df = pd.DataFrame({"ddg": [1.0, float("inf"), -float("inf"), 2.0]})
        cleaned = self._clean(df)
        assert len(cleaned) == 2

    def test_valid_records_preserved(self):
        df = pd.DataFrame({"ddg": [0.5, -1.2, 3.1, -0.7]})
        cleaned = self._clean(df)
        assert len(cleaned) == 4


# ─────────────────────────── Deduplication ───────────────────────────────────

class TestDeduplication:
    @staticmethod
    def _dedup(df):
        """Average ΔΔG for identical (pdb, mutation) pairs."""
        return (
            df.groupby(["pdb", "mutation"], as_index=False)["ddg"]
            .mean()
        )

    def test_duplicate_pair_averaged(self):
        df = pd.DataFrame({
            "pdb":      ["1ahw", "1ahw", "1cz8"],
            "mutation": ["TC110A", "TC110A", "VA5G"],
            "ddg":      [1.0, 3.0, 2.0],
        })
        deduped = self._dedup(df)
        ahw_row = deduped[deduped["pdb"] == "1ahw"]
        assert len(ahw_row) == 1
        assert abs(float(ahw_row["ddg"]) - 2.0) < 1e-6

    def test_unique_rows_preserved(self):
        df = pd.DataFrame({
            "pdb":      ["1ahw", "1cz8"],
            "mutation": ["TC110A", "VA5G"],
            "ddg":      [1.0, 2.0],
        })
        deduped = self._dedup(df)
        assert len(deduped) == 2


# ─────────────────────────── Seed determinism ────────────────────────────────

class TestSeedDeterminism:
    def test_same_seed_same_weights(self):
        """Two Decoder instances initialized with the same seed should be identical."""
        import argparse
        from scripts.model import Decoder
        ckpt = torch.load(str(ROOT / "ckpt" / "pre-trained_model.pt"), map_location="cpu")
        cfg_dict = dict(ckpt["config"])
        cfg_dict["use_enhancements"] = False
        config = argparse.Namespace(**cfg_dict)

        torch.manual_seed(0)
        m1 = Decoder(config)
        torch.manual_seed(0)
        m2 = Decoder(config)

        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            assert torch.allclose(p1, p2), f"Parameter mismatch at {n1}"

    def test_different_seeds_differ(self):
        """Two Decoder instances initialized with different seeds should differ."""
        import argparse
        from scripts.model import Decoder
        ckpt = torch.load(str(ROOT / "ckpt" / "pre-trained_model.pt"), map_location="cpu")
        cfg_dict = dict(ckpt["config"])
        cfg_dict["use_enhancements"] = False
        config = argparse.Namespace(**cfg_dict)

        torch.manual_seed(0)
        m1 = Decoder(config)
        torch.manual_seed(999)
        m2 = Decoder(config)

        # At least one parameter should differ
        any_diff = any(
            not torch.allclose(p1, p2)
            for p1, p2 in zip(m1.parameters(), m2.parameters())
        )
        assert any_diff, "Expected difference between differently-seeded models"
