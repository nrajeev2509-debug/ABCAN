"""FastAPI backend for the enhanced abCAN predictor.

Run with: uvicorn backend:app --host 127.0.0.1 --port 8000
"""

import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse

from scripts.predict_utils import load_abcan_model, predict_ddg

app = FastAPI(title="Enhanced abCAN API", version="1.0.0")
BASE_DIR = Path(__file__).resolve().parent
FRONTEND_FILE = BASE_DIR / "frontend.html"
MANIFEST_FILE = BASE_DIR / "data" / "abcan_training_manifest.json"
SAMPLE_PDBS = {
    "2B2X": {"file": BASE_DIR / "data" / "2B2X.pdb", "chains": "HL_A", "mutations": "VH50T,EH64K,FH99W,QL28S,YL52N"},
    "1AHW": {"file": BASE_DIR / "data" / "1AHW.pdb", "chains": "AB_C", "mutations": "TC110A,KC111A"},
}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=2)
def get_cached_model(use_enhancements: bool = True):
    # Keep the original abCAN checkpoint as the immutable base model, while
    # explicitly selecting the checkpoint produced by the expanded training run
    # for enhanced frontend predictions.
    configured_checkpoint = os.environ.get("ABCANN_ENHANCED_CHECKPOINT")
    enhanced_checkpoint = Path(configured_checkpoint) if configured_checkpoint else (
        Path(__file__).resolve().parent / "ckpt" / "available_egn_best_model.pt"
    )
    checkpoint_path = str(enhanced_checkpoint) if use_enhancements and enhanced_checkpoint.exists() else None
    return load_abcan_model(
        checkpoint_path=checkpoint_path,
        use_enhancements=use_enhancements,
        seed=42,
    )


@app.get("/health")
def health():
    return {"status": "ok", "service": "enhanced-abcan", "device": "cuda" if torch.cuda.is_available() else "cpu"}


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(FRONTEND_FILE)


@app.get("/api", include_in_schema=False)
def api_info():
    return {
        "service": "enhanced-abcan",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "predict": "/predict",
            "diagnostics": "/diagnostics",
            "sample": "/sample/{sample_id}",
        },
    }


@app.get("/diagnostics")
def diagnostics():
    if not MANIFEST_FILE.exists():
        raise HTTPException(status_code=404, detail="Training manifest not found")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    checkpoints = manifest.get("checkpoints", {})
    checkpoint_status = {
        key: (BASE_DIR / rel_path).exists() for key, rel_path in checkpoints.items()
    }
    paper_dir = BASE_DIR / "reports" / "paper_ranking_cv"
    biophys_file = paper_dir / "biophys_linear_final_report.json"
    rank_file = paper_dir / "paper_benchmark_report.json"
    paper_benchmark = {}
    if biophys_file.exists():
        paper_benchmark["biophys_linear"] = json.loads(biophys_file.read_text(encoding="utf-8"))
    if rank_file.exists():
        paper_benchmark["ranking_cv"] = json.loads(rank_file.read_text(encoding="utf-8"))
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "manifest": manifest,
        "checkpoint_status": checkpoint_status,
        "paper_benchmark": paper_benchmark,
    }


@app.get("/sample/{sample_id}")
def get_sample_pdb(sample_id: str):
    key = sample_id.strip().upper()
    entry = SAMPLE_PDBS.get(key)
    if not entry or not entry["file"].exists():
        raise HTTPException(status_code=404, detail=f"Sample PDB '{sample_id}' not found")
    return PlainTextResponse(
        content=entry["file"].read_text(encoding="utf-8", errors="replace"),
        headers={
            "X-Sample-Filename": f"{key}.pdb",
            "X-Sample-Chains": entry["chains"],
            "X-Sample-Mutations": entry["mutations"],
        },
    )


@app.post("/predict")
async def predict(
    pdb_file: UploadFile = File(...),
    chains_info: str = Form(...),
    mutation_info: str = Form(...),
    use_enhancements: bool = Form(True),
):
    chains_clean = chains_info.strip()
    mutation_clean = mutation_info.strip()
    if not chains_clean or not mutation_clean:
        raise HTTPException(status_code=400, detail="chains_info and mutation_info are required")

    temp_path = None
    try:
        contents = await pdb_file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="The uploaded PDB file is empty")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdb") as handle:
            handle.write(contents)
            temp_path = handle.name

        model, config, device, residual_head, alpha = get_cached_model(use_enhancements=use_enhancements)
        result = predict_ddg(
            pdb_path=temp_path,
            chains_info=chains_clean,
            mutation_info=mutation_clean,
            model=model,
            config=config,
            device=device,
            residual_head=residual_head,
            alpha=alpha,
            use_enhancements=use_enhancements,
            seed=42,
        )
        return result
    except HTTPException:
        raise
    except KeyError as exc:
        missing = exc.args[0] if exc.args else "unknown chain or residue"
        raise HTTPException(
            status_code=422,
            detail=f"The uploaded PDB does not contain chain/residue '{missing}'. Check the Chains field and mutation selection.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
