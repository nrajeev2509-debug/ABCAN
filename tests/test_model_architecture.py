"""
Category 1 — Unit Tests: Model Architecture
Tests EGNNLayer, Decoder (baseline & EGN mode), residual heads,
and verifies that ckpt/pre-trained_model.pt is untouched.
"""
import sys
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.model import (
    Decoder,
    EGNNLayer,
    ResidualCorrectionHead,
    LinearResidualModel,
)
from tests.conftest import PRETRAINED_CKPT, EGN_BEST_CKPT, CKPT_DIR


# ─────────────────────────── EGNNLayer ───────────────────────────────────────

class TestEGNNLayer:
    def test_output_shape(self):
        """EGNNLayer should return node features of same shape as input."""
        layer = EGNNLayer(node_dim=64, coord_dim=3, num_heads=4, dropout=0.0)
        B, N, K = 2, 20, 8
        h = torch.randn(B, N, 64)
        coords = torch.randn(B, N, 3)
        # build a simple neighbour index (each node points to its own first K neighbours)
        idx = torch.arange(N).unsqueeze(0).unsqueeze(0).expand(B, N, -1)[:, :, :K]
        idx = idx % N
        mask = torch.ones(B, N)
        out = layer(h, coords, idx, mask)
        assert out.shape == (B, N, 64), f"Expected ({B},{N},64), got {out.shape}"

    def test_zero_mask_gives_zero_delta(self):
        """With a zero mask all updates should vanish (gate is data-driven, residual ≈ 0)."""
        layer = EGNNLayer(node_dim=64, coord_dim=3, num_heads=4, dropout=0.0)
        layer.eval()
        B, N, K = 1, 10, 4
        h = torch.zeros(B, N, 64)
        coords = torch.zeros(B, N, 3)
        idx = torch.zeros(B, N, K, dtype=torch.long)
        mask = torch.zeros(B, N)   # all masked out
        out = layer(h, coords, idx, mask)
        # output should remain all-zero (mask zeros out messages)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-5), \
            "Expected zero output for zero-masked input"


# ─────────────────────────── Decoder / baseline ──────────────────────────────

class TestDecoderBaseline:
    def test_load_strict(self):
        """pre-trained_model.pt must load with strict=True under baseline config."""
        assert PRETRAINED_CKPT.exists(), f"Missing {PRETRAINED_CKPT}"
        ckpt = torch.load(str(PRETRAINED_CKPT), map_location="cpu")
        import argparse
        cfg_dict = dict(ckpt["config"])
        cfg_dict["use_enhancements"] = False
        config = argparse.Namespace(**cfg_dict)
        model = Decoder(config)
        missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=True)
        # strict=True raises if keys mismatch; also double-check manually
        assert len(missing) == 0, f"Missing keys: {missing}"
        assert len(unexpected) == 0, f"Unexpected keys: {unexpected}"

    def test_pretrained_checkpoint_untouched(self):
        """git diff must show NO changes to pre-trained_model.pt."""
        result = subprocess.run(
            ["git", "diff", "--stat", "ckpt/pre-trained_model.pt"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        # git diff returns empty stdout if file is unmodified
        stdout = result.stdout.strip()
        assert stdout == "", \
            f"pre-trained_model.pt has been modified!\ngit diff:\n{stdout}"

    def test_new_checkpoints_distinct(self):
        """New EGN checkpoint must exist and differ from the pretrained one."""
        assert EGN_BEST_CKPT.exists(), f"Missing {EGN_BEST_CKPT}"
        pre_data = PRETRAINED_CKPT.read_bytes()
        egn_data = EGN_BEST_CKPT.read_bytes()
        assert pre_data != egn_data, "EGN checkpoint is byte-identical to pre-trained — something is wrong"

    def test_all_new_checkpoints_exist(self):
        """All named new checkpoints must exist on disk."""
        expected = [
            "egn_best_model.pt",
            "egn_residual_calibrated_model.pt",
        ]
        for name in expected:
            path = CKPT_DIR / name
            assert path.exists(), f"Expected checkpoint {path} not found"


# ─────────────────────────── Decoder / EGN forward ───────────────────────────

class TestDecoderEGNForward:
    def test_forward_returns_tuple_with_features(self, baseline_model):
        """With return_features=True, Decoder should return (pred, feat) with feat.shape==[1,128]."""
        model, config, device, _, _ = baseline_model
        # We test the architecture shape with a known PDB file
        from scripts.process_input import Proteins, completize, get_chains_dict
        pdb = str(ROOT / "data" / "1AHW.pdb")
        protein = Proteins(pdb, "AB_C")
        mutated = get_chains_dict("TC110A,KC111A", protein.complex)
        inputs = completize(mutated, getattr(config, "esm", None), device=device)
        inputs = [t.to(device) for t in inputs]
        with torch.no_grad():
            ddg, feat = model(*inputs, return_features=True)
        assert ddg.shape == torch.Size([1]), f"Expected scalar pred, got {ddg.shape}"
        assert feat.shape[-1] == 128, f"Expected feature dim 128, got {feat.shape}"
        assert feat.dim() in (2, 3), f"Unexpected feature tensor rank: {feat.dim()}"

    def test_baseline_scalar_output(self, baseline_model):
        """Without return_features, Decoder returns a scalar tensor."""
        model, config, device, _, _ = baseline_model
        from scripts.process_input import Proteins, completize, get_chains_dict
        pdb = str(ROOT / "data" / "1AHW.pdb")
        protein = Proteins(pdb, "AB_C")
        mutated = get_chains_dict("TC110A,KC111A", protein.complex)
        inputs = completize(mutated, getattr(config, "esm", None), device=device)
        inputs = [t.to(device) for t in inputs]
        with torch.no_grad():
            out = model(*inputs)
        assert isinstance(out, torch.Tensor)
        assert out.numel() == 1, f"Expected 1-element output, got {out.numel()}"


# ─────────────────────────── Residual heads ──────────────────────────────────

class TestResidualHeads:
    def _random_inputs(self, N=4, fdim=128):
        feats = torch.randn(N, fdim)
        base_pred = torch.randn(N)
        return feats, base_pred

    def test_linear_residual_output_shape(self):
        head = LinearResidualModel(feature_dim=128)
        feats, base_pred = self._random_inputs()
        out = head(feats, base_pred)
        assert out.shape == (4,), f"Expected (4,), got {out.shape}"

    def test_linear_residual_zero_init(self):
        """Fresh LinearResidualModel should output near-zero (zero-initialized weights)."""
        head = LinearResidualModel(feature_dim=128)
        feats, base_pred = self._random_inputs()
        out = head(feats, base_pred)
        assert torch.allclose(out, torch.zeros(4), atol=1e-6), \
            f"Expected zero output from zero-init head, got {out}"

    def test_mlp_residual_output_shape(self):
        head = ResidualCorrectionHead(feature_dim=128, hidden_dim=16, dropout=0.0)
        feats, base_pred = self._random_inputs()
        out = head(feats, base_pred)
        assert out.shape == (4,), f"Expected (4,), got {out.shape}"

    def test_mlp_residual_zero_init(self):
        """Fresh ResidualCorrectionHead should also output near-zero."""
        head = ResidualCorrectionHead(feature_dim=128, hidden_dim=16, dropout=0.0)
        feats, base_pred = self._random_inputs()
        out = head(feats, base_pred)
        assert torch.allclose(out, torch.zeros(4), atol=1e-6), \
            f"Expected zero output from zero-init MLP head, got {out}"

    def test_linear_residual_single_sample(self):
        """Test with a single-sample (N=1) input."""
        head = LinearResidualModel(feature_dim=128)
        # Simulate the shape returned by Decoder.forward(return_features=True) for 1 sample
        feats = torch.randn(1, 128)
        base_pred = torch.tensor([2.0])
        out = head(feats, base_pred)
        assert out.shape == (1,), f"Expected (1,), got {out.shape}"

    def test_linear_residual_3d_features(self):
        """3-D feature tensor [1, 1, 128] should be squeezed correctly."""
        head = LinearResidualModel(feature_dim=128)
        feats = torch.randn(1, 1, 128)
        base_pred = torch.tensor([1.5])
        out = head(feats, base_pred)
        assert out.shape == (1,), f"Expected (1,), got {out.shape}"

    def test_egn_checkpoint_has_linear_weights(self):
        """EGN best checkpoint must contain linear layer weights."""
        assert EGN_BEST_CKPT.exists()
        ckpt = torch.load(str(EGN_BEST_CKPT), map_location="cpu")
        sd = ckpt.get("state_dict", ckpt.get("head_state_dict", {}))
        assert "linear.weight" in sd, \
            f"Expected 'linear.weight' in checkpoint state dict. Keys: {list(sd.keys())[:10]}"
