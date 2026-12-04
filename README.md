# Enhanced abCAN

An antibody–antigen affinity prediction project based on the original abCAN model, with residual-model checkpoints, benchmark data, a command-line predictor, and optional web interfaces.

## Requirements

- Python 3.10 or newer
- CPU works for inference; a compatible NVIDIA CUDA setup can accelerate it
- Install PyTorch for your platform. The default `pip` package is suitable for CPU use; for CUDA, follow the current installation selector at [pytorch.org](https://pytorch.org/get-started/locally/).

The checked-in model checkpoints and project data are included in the repository. Python virtual environments are machine-specific and are intentionally excluded; create a fresh one on each computer.

## Install

### Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux or macOS

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Predict from the command line

The input is a wild-type antibody–antigen PDB structure, chain identifiers, and mutation list. For example:

```bash
python predict.py ./data/2B2X.pdb HL_A VH50T,EH64K,FH99W,QL28S,YL52N
```

The command prints the predicted change in binding affinity (ΔΔG, kcal/mol). Check that the chain and residue identifiers match the supplied PDB file.

## Web dashboard

Start the API and dashboard from the project root:

```bash
uvicorn backend:app --host 127.0.0.1 --port 8000
```

Then open <http://127.0.0.1:8000/> in your browser. The dashboard is served by FastAPI; no separate frontend server is needed. It includes sample structures, model diagnostics, and mutation prediction.

The API also provides interactive documentation at <http://127.0.0.1:8000/docs> and these endpoints:

- `GET /health` for service status
- `GET /diagnostics` for checkpoint and benchmark details
- `GET /sample/{sample_id}` for bundled example structures
- `POST /predict` for predictions

The optional Streamlit interface is still available:

```bash
streamlit run app.py
```

The dashboard accepts a PDB file, antibody/antigen chains (for example `HL_A`), and mutations (for example `VH50T,EH64K`).

## Project contents

- `ckpt/` contains the original pretrained model and enhanced checkpoints.
- `data/` contains structures, training and benchmark data, and preprocessing artifacts used by this project.
- `scripts/` contains model, preprocessing, training, and prediction code.
- `tests/` contains the project test suite.

Some training and benchmark scripts use the included caches and datasets. The web predictor uses the pretrained checkpoint and the default enhanced checkpoint configured in `backend.py`.
