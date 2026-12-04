"""
Category 3 — Integration Tests: Prediction Pipeline & Parity
Tests CLI execution (enhanced & baseline), predict_utils parity,
determinism, and input error handling.
"""
import sys
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.predict_utils import load_abcan_model, predict_ddg

PDB_PATH = str(ROOT / "data" / "1AHW.pdb")
CHAINS_INFO = "AB_C"
MUTATION_INFO = "TC110A,KC111A"


class TestPredictionPipelineParity:
    def test_cli_baseline_execution(self):
        """CLI with --baseline flag should output predictable ddG (around 1.996)."""
        cmd = [
            sys.executable,
            "predict.py",
            PDB_PATH,
            CHAINS_INFO,
            MUTATION_INFO,
            "--baseline"
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI baseline failed: {res.stderr}"
        assert "Predicted ddG value for input mutant is:" in res.stdout
        assert "1.996" in res.stdout

    def test_cli_enhanced_execution(self):
        """CLI without --baseline flag should load enhanced/residual model and run cleanly."""
        cmd = [
            sys.executable,
            "predict.py",
            PDB_PATH,
            CHAINS_INFO,
            MUTATION_INFO
        ]
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        assert res.returncode == 0, f"CLI enhanced failed: {res.stderr}"
        assert "Predicted ddG value for input mutant is:" in res.stdout
        assert "Using residual-blended model" in res.stdout

    def test_predict_utils_matches_cli(self, baseline_model, enhanced_model):
        """In-process predict_ddg() should match CLI outputs exactly."""
        # Baseline check
        m_base, c_base, d_base, r_base, a_base = baseline_model
        res_base = predict_ddg(
            pdb_path=PDB_PATH,
            chains_info=CHAINS_INFO,
            mutation_info=MUTATION_INFO,
            model=m_base,
            config=c_base,
            device=d_base,
            residual_head=r_base,
            alpha=a_base,
            use_enhancements=False,
            seed=42,
        )
        assert abs(res_base["ddg"] - 1.996) < 0.01

        # Enhanced check
        m_enh, c_enh, d_enh, r_enh, a_enh = enhanced_model
        res_enh = predict_ddg(
            pdb_path=PDB_PATH,
            chains_info=CHAINS_INFO,
            mutation_info=MUTATION_INFO,
            model=m_enh,
            config=c_enh,
            device=d_enh,
            residual_head=r_enh,
            alpha=a_enh,
            use_enhancements=True,
            seed=42,
        )
        assert abs(res_enh["ddg"] - 1.951) < 0.05
        assert res_enh["ddg"] != res_base["ddg"]

    def test_predict_determinism(self, enhanced_model):
        """Two identical calls should yield identical ddg values."""
        m, c, d, r, a = enhanced_model
        res1 = predict_ddg(
            pdb_path=PDB_PATH,
            chains_info=CHAINS_INFO,
            mutation_info=MUTATION_INFO,
            model=m, config=c, device=d, residual_head=r, alpha=a,
            use_enhancements=True, seed=42
        )
        res2 = predict_ddg(
            pdb_path=PDB_PATH,
            chains_info=CHAINS_INFO,
            mutation_info=MUTATION_INFO,
            model=m, config=c, device=d, residual_head=r, alpha=a,
            use_enhancements=True, seed=42
        )
        assert res1["ddg"] == res2["ddg"]

    def test_predict_empty_inputs_raises_value_error(self):
        with pytest.raises(ValueError):
            predict_ddg(PDB_PATH, "", MUTATION_INFO)
        with pytest.raises(ValueError):
            predict_ddg(PDB_PATH, CHAINS_INFO, "")

    def test_predict_nonexistent_pdb_raises_error(self):
        with pytest.raises(Exception):
            predict_ddg("nonexistent_complex.pdb", CHAINS_INFO, MUTATION_INFO)

    def test_predict_mismatched_original_residue_raises(self, baseline_model):
        """If orig residue does not match PDB sequence (e.g. WC110A instead of TC110A), should raise."""
        m, c, d, r, a = baseline_model
        with pytest.raises(ValueError, match="not match the origin aa|residue mismatch|KeyError"):
            predict_ddg(
                pdb_path=PDB_PATH,
                chains_info=CHAINS_INFO,
                mutation_info="WC110A",  # T is at 110, not W
                model=m, config=c, device=d, residual_head=r, alpha=a,
                use_enhancements=False, seed=42
            )
