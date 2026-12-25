"""FastAPI routes for the DIP image-detection site and JSON APIs."""

import json
import inspect
import logging
import tempfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from config import (
    DATASETS,
    DEFAULT_SENSITIVITY,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.dip_lab import run_dip_operation
from src.predict import patch_heatmap, predict_image

LOGGER = logging.getLogger(__name__)
WEBAPP_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = WEBAPP_DIR / "templates"
STATIC_DIR = WEBAPP_DIR / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
ALLOWED_IMAGE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}

app = FastAPI(
    title="SignalSight — AI Image Analysis",
    description="DIP diagnostics, classical ML profiles, and a CIFAKE CNN.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount(
    "/results",
    StaticFiles(directory=RESULTS_DIR, check_dir=False),
    name="results",
)
templates = Jinja2Templates(directory=TEMPLATE_DIR)


def _general_audit_status() -> str:
    audit_path = RESULTS_DIR / "general" / "audit_general.json"
    if not audit_path.is_file():
        return "not_audited"
    with audit_path.open("r", encoding="utf-8") as file:
        audit_report = json.load(file)
    return str(audit_report.get("status", "shortcut-affected"))


def _ensure_general_profile_available(dataset_id: str) -> None:
    if dataset_id == "general" and _general_audit_status() != "reliable":
        raise HTTPException(
            status_code=503,
            detail=(
                "The General profile is unavailable because its shortcut audit "
                "has not passed. Use another detection profile."
            ),
        )


def _dataset_context() -> List[Dict[str, object]]:
    """Return registered datasets with explicit model availability."""
    datasets = []
    display_names = {
        "cifake": "CIFAKE - small objects (32x32)",
        "highres_faces": "Faces (256x256)",
        "biggan": "BigGAN / ImageNet-style objects (128x128)",
        "general": "General - mixed real and AI-generated images (128x128)",
    }
    for dataset_id, dataset in DATASETS.items():
        model_dir = MODELS_DIR / dataset_id
        metadata_path = model_dir / "metadata.json"
        metadata = {}
        if metadata_path.is_file():
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)
        deep_metadata_path = model_dir / "deep_learning_metadata.json"
        deep_metadata = {}
        if deep_metadata_path.is_file():
            with deep_metadata_path.open("r", encoding="utf-8") as file:
                deep_metadata = json.load(file)
        deep_model_path = Path(
            str(deep_metadata.get("model_path", model_dir / "cifake_cnn.pt"))
        )
        if not deep_model_path.is_absolute():
            deep_model_path = model_dir / deep_model_path
        deep_learning_trained = deep_model_path.is_file() and (
            deep_metadata_path.is_file()
            or metadata.get("model_type") == "pytorch_cnn"
        )
        active_model_path = Path(
            str(metadata.get("model_path", model_dir / "best_model.joblib"))
        )
        if not active_model_path.is_absolute():
            active_model_path = model_dir / active_model_path
        active_model_available = (
            metadata_path.is_file()
            and active_model_path.is_file()
            and metadata.get("model_type") != "pytorch_cnn"
        )
        if (
            dataset_id == "cifake"
            and metadata.get("model_type") == "pytorch_cnn"
        ):
            active_model_available = False
        training_command = f"python main.py train --dataset {dataset_id}"
        availability_reason = (
            "Active classical DIP model is ready."
            if active_model_available
            else (
                "The CIFAKE CNN is a separate baseline; train the active classical DIP model."
                if dataset_id == "cifake" and deep_learning_trained
                else "No active trained model artifact is available."
            )
        )
        audit_status = None
        if dataset_id == "general":
            audit_status = _general_audit_status()
            if audit_status != "reliable":
                continue
            training_command = (
                "python main.py audit --dataset general "
                "&& python main.py train --dataset general "
                "--reencode-jpeg-quality 90"
            )
            if not active_model_available:
                availability_reason = (
                    "General profile audit passed, but no active trained model "
                    "artifact is available."
                )
        datasets.append(
            {
                "id": dataset_id,
                "name": dataset.name,
                "display_name": display_names.get(dataset_id, dataset.name),
                "image_size": dataset.image_size,
                "profile": dataset.profile,
                "domain_id": dataset.domain_id,
                "inference_mode": dataset.inference_mode,
                "trained": active_model_available,
                "availability": "ready" if active_model_available else "not_trained",
                "availability_reason": availability_reason,
                "training_command": training_command,
                "deep_learning_baseline_trained": deep_learning_trained,
                **(
                    {
                        "audit_status": audit_status,
                        "reliable": audit_status == "reliable",
                        "availability": (
                            "audit_passed"
                            if audit_status == "reliable"
                            else (
                                "shortcut_affected"
                                if audit_status == "shortcut-affected"
                                else "not_audited"
                            )
                        ),
                    }
                    if dataset_id == "general"
                    else {}
                ),
            }
        )
    return datasets


def _template_context(request: Request, active_page: str) -> Dict[str, object]:
    """Build shared layout context for all rendered pages."""
    datasets = _dataset_context()
    default_dataset = next(
        (dataset for dataset in datasets if dataset["trained"]),
        datasets[0] if datasets else None,
    )
    return {
        "request": request,
        "active_page": active_page,
        "datasets": datasets,
        "default_dataset_id": default_dataset["id"] if default_dataset else None,
    }


def _render_template(
    request: Request,
    template_name: str,
    context: Dict[str, object],
) -> HTMLResponse:
    """Render templates across both legacy and request-first Starlette APIs."""
    template_response = templates.TemplateResponse
    parameters = inspect.signature(template_response).parameters
    if "request" in parameters:
        return template_response(
            request=request,
            name=template_name,
            context=context,
        )
    return template_response(template_name, context)


def _home_statistics() -> Dict[str, object]:
    """Return non-performance project counts for the landing page."""
    return {
        "registered_datasets": len(DATASETS),
        "feature_count": 409,
    }


def _read_csv(path: Path) -> List[Dict[str, object]]:
    """Read a saved CSV into JSON-compatible row dictionaries."""
    if not path.is_file():
        return []
    table = pd.read_csv(path).astype(object)
    return table.where(pd.notna(table), None).to_dict(orient="records")


async def _validated_image_payload(image: UploadFile) -> tuple[str, bytes]:
    """Validate an image upload and return its suffix and in-memory bytes."""
    suffix = Path(image.filename or "").suffix.lower()
    expected_type = ALLOWED_IMAGE_TYPES.get(suffix)
    if expected_type is None or image.content_type != expected_type:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, WebP, or BMP image with a matching file type.",
        )
    payload = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image is too large. Maximum upload size is 10 MB.",
        )
    if not payload:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    return suffix, payload


@app.get("/", response_class=HTMLResponse, name="home")
async def home(request: Request) -> HTMLResponse:
    """Render the project landing page."""
    context = _template_context(request, "home")
    context["statistics"] = _home_statistics()
    return _render_template(request, "index.html", context)


@app.get("/detector", response_class=HTMLResponse, name="detector")
async def detector_page(request: Request) -> HTMLResponse:
    """Render the interactive image detector."""
    return _render_template(
        request,
        "detector.html",
        _template_context(request, "detector"),
    )


@app.get("/dip-lab", response_class=HTMLResponse, name="dip_lab")
async def dip_lab_page(request: Request) -> HTMLResponse:
    """Render the interactive digital-image-processing lab."""
    return _render_template(
        request,
        "dip_lab.html",
        _template_context(request, "dip_lab"),
    )


@app.get("/analysis", response_class=HTMLResponse, name="analysis")
async def analysis_page(request: Request) -> HTMLResponse:
    """Render the results dashboard."""
    return _render_template(
        request,
        "analysis.html",
        _template_context(request, "analysis"),
    )


@app.get("/theory", response_class=HTMLResponse, name="theory")
async def theory_page(request: Request) -> HTMLResponse:
    """Render concise explanations of the DIP feature families."""
    return _render_template(
        request,
        "theory.html",
        _template_context(request, "theory"),
    )


@app.get("/about", response_class=HTMLResponse, name="about")
async def about_page(request: Request) -> HTMLResponse:
    """Render the project overview and evaluation methodology."""
    return _render_template(
        request,
        "about.html",
        _template_context(request, "about"),
    )


@app.get("/api/datasets")
async def list_datasets() -> Dict[str, object]:
    """List dataset/model choices for the detector."""
    return {"datasets": _dataset_context()}


@app.post("/api/predict")
async def api_predict(
    image: UploadFile = File(...),
    dataset_id: str = Form(...),
    sensitivity: str = Form(DEFAULT_SENSITIVITY),
    image_domain: str | None = Form(None),
) -> Dict[str, object]:
    """Validate an image upload and run the matching saved detector."""
    if dataset_id not in DATASETS:
        raise HTTPException(
            status_code=404,
            detail="Choose a registered dataset model.",
        )
    _ensure_general_profile_available(dataset_id)
    suffix, payload = await _validated_image_payload(image)

    try:
        with tempfile.TemporaryDirectory(prefix="dip-image-") as directory:
            image_path = Path(directory) / f"upload{suffix}"
            image_path.write_bytes(payload)
            result = await run_in_threadpool(
                predict_image,
                image_path,
                dataset_id,
                sensitivity=sensitivity,
                image_domain=image_domain or None,
            )
            image_info = result.get("image_info")
            if not isinstance(image_info, dict):
                image_info = {}
            source_size = result.get("source_size")
            if not isinstance(source_size, dict):
                decoded_image = cv2.imdecode(
                    np.frombuffer(payload, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
                if decoded_image is None:
                    raise HTTPException(
                        status_code=422,
                        detail="The uploaded image could not be decoded.",
                    )
                decoded_height, decoded_width = decoded_image.shape[:2]
                source_size = {
                    "width": decoded_width,
                    "height": decoded_height,
                }
            image_info.update(
                {
                    "file_name": image.filename or "uploaded image",
                    "original_resolution": source_size,
                    "format": image_info.get(
                        "format",
                        Path(image.filename or "").suffix.lstrip(".").upper(),
                    ),
                    "size_bytes": len(payload),
                }
            )
            result["image_info"] = image_info
            return result
    except FileNotFoundError as error:
        LOGGER.info("Prediction model is unavailable for %s: %s", dataset_id, error)
        raise HTTPException(
            status_code=503,
            detail=(
                f"This profile is not trained. Train it with "
                f"`python main.py train --dataset {dataset_id}`."
            ),
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/patch-heatmap")
async def api_patch_heatmap(
    image: UploadFile = File(...),
    dataset_id: str = Form(...),
) -> Dict[str, object]:
    """Return temporary patch scores for a single uploaded image."""
    if dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Choose a registered dataset model.")
    _ensure_general_profile_available(dataset_id)
    _, payload = await _validated_image_payload(image)
    encoded = np.frombuffer(payload, dtype=np.uint8)
    decoded_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise HTTPException(status_code=422, detail="The uploaded image could not be decoded.")
    height, width = decoded_bgr.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large for patch analysis.",
        )
    image_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    try:
        return await run_in_threadpool(patch_heatmap, image_rgb, dataset_id)
    except FileNotFoundError as error:
        LOGGER.info("Patch analysis model is unavailable for %s: %s", dataset_id, error)
        raise HTTPException(
            status_code=503,
            detail="This model has not been trained yet.",
        ) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/dip-lab")
async def api_dip_lab(
    image: UploadFile = File(...),
    operation: str = Form(...),
    kernel_size: int = Form(5),
    canny_low: int = Form(50),
    canny_high: int = Form(150),
    low_cut: float = Form(0.08),
    high_cut: float = Form(0.2),
    wavelet_level: int = Form(2),
    denoise_strength: int = Form(10),
) -> Dict[str, object]:
    """Run one in-memory DIP operation on the uploaded image."""
    _, payload = await _validated_image_payload(image)
    decoded_bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded_bgr is None:
        raise HTTPException(status_code=422, detail="The uploaded image could not be decoded.")
    height, width = decoded_bgr.shape[:2]
    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large for DIP Lab processing.",
        )
    image_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    try:
        return await run_in_threadpool(
            run_dip_operation,
            image_rgb,
            operation,
            kernel_size,
            canny_low,
            canny_high,
            low_cut,
            high_cut,
            wavelet_level,
            denoise_strength,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/results/{dataset_id}")
async def api_results(dataset_id: str) -> Dict[str, object]:
    """Return saved evaluation, ablation, cross-domain, and visualization data."""
    if dataset_id not in DATASETS:
        raise HTTPException(status_code=404, detail="Unknown dataset.")
    metrics_path = RESULTS_DIR / dataset_id / "metrics.json"
    if not metrics_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"No saved results for '{dataset_id}'. Run the experiments first.",
        )
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    ablation_rows = _read_csv(RESULTS_DIR / dataset_id / "ablation.csv")
    robustness_rows = _read_csv(RESULTS_DIR / dataset_id / "robustness.csv")
    frequency_rows = _read_csv(RESULTS_DIR / dataset_id / "frequency_ablation.csv")
    diagnostics_path = RESULTS_DIR / dataset_id / "diagnostics.json"
    diagnostics = {}
    if diagnostics_path.is_file():
        with diagnostics_path.open("r", encoding="utf-8") as file:
            diagnostics = json.load(file)
    resolution_rows = _read_csv(RESULTS_DIR / "comparison" / "resolution_study.csv")
    cross_rows = _read_csv(
        RESULTS_DIR / "comparison" / "cross_dataset_generalization.csv"
    )
    spectral_rows = _read_csv(
        RESULTS_DIR / dataset_id / "spectral_summary.csv"
    )
    importance_rows = _read_csv(
        RESULTS_DIR / dataset_id / "random_forest_feature_importance.csv"
    )
    return {
        "dataset_id": dataset_id,
        "metrics": metrics,
        "ablation_comparison": ablation_rows,
        "robustness": robustness_rows,
        "frequency_ablation": frequency_rows,
        "diagnostics": diagnostics,
        "resolution_study": resolution_rows,
        "cross_dataset_generalization": cross_rows,
        "spectral_summary": spectral_rows,
        "feature_importance": importance_rows[:20],
        "assets": {
            "spectral_analysis": f"/results/{dataset_id}/spectral_analysis.png",
            "confusion_matrix": f"/results/{dataset_id}/confusion_matrix.png",
            "roc_curve": f"/results/{dataset_id}/roc_curve.png",
            "feature_importance": f"/results/{dataset_id}/feature_importance.png",
        },
        "available": {
            "ablation": bool(ablation_rows),
            "robustness": bool(robustness_rows),
            "frequency_ablation": bool(frequency_rows),
            "failure_cases": bool(diagnostics.get("failure_cases")),
            "resolution_study": bool(resolution_rows),
            "cross_dataset_generalization": bool(cross_rows),
            "spectral_summary": bool(spectral_rows),
            "feature_importance": bool(importance_rows),
        },
    }
