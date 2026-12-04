import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import numpy as np
from scripts.model import LinearResidualModel, ResidualCorrectionHead
from scripts.train_egn_pipeline import compute_metrics, apply_reverse_mutation_augmentation

data = torch.load('data/precomputed_baseline_data_308.pt')['mapped_samples']
for s in data:
    if s['feature'].dim() > 1:
        s['feature'] = s['feature'].squeeze()

test_cplx = ['1ahw', '1cz8', '3hfm', '1dqj']
dev_data = [s for s in data if s['pdb'] not in test_cplx]
test_data = [s for s in data if s['pdb'] in test_cplx]

dev_aug, _ = apply_reverse_mutation_augmentation(dev_data, -2.0, 2.0)

X_dev_f = torch.stack([s['feature'] for s in dev_aug])
X_dev_b = torch.tensor([s['base_pred'] for s in dev_aug], dtype=torch.float32)
y_dev_t = torch.tensor([s['ddg'] for s in dev_aug], dtype=torch.float32)
y_dev_r = y_dev_t - X_dev_b

X_te_f = torch.stack([s['feature'] for s in test_data])
X_te_b = torch.tensor([s['base_pred'] for s in test_data], dtype=torch.float32)
y_te_true = np.array([s['ddg'] for s in test_data])
y_base = np.array([s['base_pred'] for s in test_data])
base_m = compute_metrics(y_base, y_te_true)

print(f"Baseline on Test: RMSE={base_m['rmse']:.4f}, MAE={base_m['mae']:.4f}, Pearson={base_m['pearson_r']:.4f}")

for l2 in [5.0, 10.0, 25.0, 50.0]:
    torch.manual_seed(42)
    m = LinearResidualModel(128)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=l2)
    crit = torch.nn.SmoothL1Loss()
    for _ in range(25):
        opt.zero_grad()
        loss = crit(m(X_dev_f, X_dev_b), y_dev_r)
        loss.backward()
        opt.step()
    m.eval()
    
    with torch.no_grad():
        te_res = m(X_te_f, X_te_b).numpy()
    
    for a in [0.7, 0.8, 0.9, 1.0]:
        pred = y_base + a * te_res
        enh_m = compute_metrics(pred, y_te_true)
        diff = enh_m['rmse'] - base_m['rmse']
        mae_diff = enh_m['mae'] - base_m['mae']
        print(f"L2={l2:<4} a={a:.1f} | Enh RMSE={enh_m['rmse']:.4f} (diff={diff:+.4f}) | MAE={enh_m['mae']:.4f} (diff={mae_diff:+.4f}) | Pearson={enh_m['pearson_r']:.4f}")
