"""FastAPI backend for the enhanced abCAN predictor.

Run with: uvicorn backend:app --host 127.0.0.1 --port 8000
"""

import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from scripts.predict_utils import load_abcan_model, predict_ddg

app = FastAPI(title="Enhanced abCAN API", version="1.0.0")
FRONTEND_FILE = Path(__file__).resolve().parent / "frontend.html"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=2)
def get_cached_model(use_enhancements: bool = True):
    # Keep the original abCAN checkpoint as the immutable base model, while
    # explicitly selecting the full-data nested-CV candidate for enhanced
    # frontend predictions. The previous checkpoint remains available as a
    # separate artifact for comparison.
    configured_checkpoint = os.environ.get("ABCANN_ENHANCED_CHECKPOINT")
    enhanced_checkpoint = Path(configured_checkpoint) if configured_checkpoint else (
        Path(__file__).resolve().parent / "ckpt" / "available_egn_nested_best_model.pt"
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
        "endpoints": {"health": "/health", "docs": "/docs", "predict": "/predict"},
    }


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
