import argparse
import os
import torch
import torch.nn as nn

from scripts.model import Decoder, ResidualCorrectionHead, LinearResidualModel
from scripts.process_input import Proteins, completize, get_chains_dict

DEFAULT_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpt", "pre-trained_model.pt")
EGN_BEST_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpt", "egn_best_model.pt")
RESIDUAL_CV_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpt", "residual_blended_cv_model.pt")
RESIDUAL_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpt", "residual_blended_model.pt")
ENHANCED_CHECKPOINT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ckpt", "enhanced_model.pt")


class EnsembleResidualModel(nn.Module):
    """Inference equivalent of the linear+MLP ensemble used during training."""

    def __init__(self, feature_dim=128, hidden_dim=32, dropout=0.1):
        super().__init__()
        self.linear_head = LinearResidualModel(feature_dim=feature_dim)
        self.mlp_head = ResidualCorrectionHead(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

    def forward(self, features, base_pred):
        return 0.5 * (
            self.linear_head(features, base_pred)
            + self.mlp_head(features, base_pred)
        )


def load_abcan_model(checkpoint_path=None, use_enhancements=True, device=None, seed=42):
    """Deterministically load abCAN model, preserving pretrained weights and checkpoint compatibility."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_ckpt_path = DEFAULT_CHECKPOINT
    checkpoint = torch.load(base_ckpt_path, map_location=device)
    config_dict = dict(checkpoint["config"])
    config_dict["use_enhancements"] = False
    config = argparse.Namespace(**config_dict)

    if seed is not None:
        torch.manual_seed(seed)

    model = Decoder(config).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()

    residual_head = None
    alpha = 0.0

    if use_enhancements:
        if checkpoint_path and os.path.exists(checkpoint_path):
            res_path = checkpoint_path
        elif os.path.exists(EGN_BEST_CHECKPOINT):
            res_path = EGN_BEST_CHECKPOINT
        elif os.path.exists(RESIDUAL_CV_CHECKPOINT):
            res_path = RESIDUAL_CV_CHECKPOINT
        elif os.path.exists(RESIDUAL_CHECKPOINT):
            res_path = RESIDUAL_CHECKPOINT
        else:
            res_path = ENHANCED_CHECKPOINT

        if os.path.exists(res_path):
            res_ckpt = torch.load(res_path, map_location=device)
            head_state = res_ckpt.get("state_dict", res_ckpt.get("head_state_dict", None))
            cand = res_ckpt.get("candidate", res_ckpt.get("config", {}))
            alpha = float(res_ckpt.get("alpha", 0.0))
            if head_state is not None:
                candidate_type = cand.get("type", "") if isinstance(cand, dict) else ""
                if candidate_type == "ensemble" or any(k.startswith("linear_head.") for k in head_state):
                    residual_head = EnsembleResidualModel(
                        feature_dim=128,
                        hidden_dim=cand.get("hidden_dim", 32),
                        dropout=cand.get("dropout", 0.1),
                    ).to(device)
                elif candidate_type == "linear" or "linear.weight" in head_state:
                    residual_head = LinearResidualModel(feature_dim=128).to(device)
                else:
                    residual_head = ResidualCorrectionHead(
                        feature_dim=128,
                        hidden_dim=cand.get("hidden_dim", 32),
                        dropout=cand.get("dropout", 0.2),
                    ).to(device)
                if isinstance(residual_head, ResidualCorrectionHead) and any(k.startswith('mlp_head.') for k in head_state):
                    head_state = {
                        k[len('mlp_head.'):]: v
                        for k, v in head_state.items()
                        if k.startswith('mlp_head.')
                    }
                residual_head.load_state_dict(head_state)
                residual_head.eval()

    return model, config, device, residual_head, alpha



def predict_ddg(
    pdb_path,
    chains_info,
    mutation_info,
    model=None,
    config=None,
    device=None,
    residual_head=None,
    alpha=0.0,
    use_enhancements=True,
    checkpoint_path=None,
    seed=42,
):
    """Unified, deterministic prediction for both CLI and API."""
    chains_info = chains_info.strip()
    mutation_info = mutation_info.strip()

    if not chains_info or not mutation_info:
        raise ValueError("chains_info and mutation_info are required and cannot be empty")

    if model is None:
        model, config, device, residual_head, alpha = load_abcan_model(
            checkpoint_path=checkpoint_path,
            use_enhancements=use_enhancements,
            device=device,
            seed=seed,
        )
    elif device is None:
        device = next(model.parameters()).device

    protein = Proteins(pdb_path, chains_info)
    mutated = get_chains_dict(mutation_info, protein.complex)
    model_input = completize(mutated, getattr(config, "esm", None), device=device)
    model_input = [t.to(device) for t in model_input]

    with torch.no_grad():
        if use_enhancements and residual_head is not None and alpha > 0.0:
            base_pred, feat = model(*model_input, return_features=True)
            res = residual_head(feat, base_pred)
            ddg = float((base_pred + alpha * res).item())
        else:
            ddg = float(model(*model_input).item())

    return {
        "ddg": ddg,
        "unit": "kcal/mol",
        "device": str(device),
        "model": "residual-blended-abcan" if (use_enhancements and alpha > 0.0) else "baseline-abcan",
        "use_enhancements": use_enhancements,
        "alpha": alpha if use_enhancements else 0.0,
    }

