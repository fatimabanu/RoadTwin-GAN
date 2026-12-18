"""End-to-End Integration Verification Test Suite for RoadTwin-GAN.

Tests all frontend-serving routes, static assets, and backend REST APIs.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app
from config import ARTIFACTS_DIR, DB_PATH


@pytest.fixture
def client(tmp_path: Path):
    db_file = tmp_path / "test_civic.db"
    app = create_app(artifacts_dir=ARTIFACTS_DIR, db_path=db_file)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_frontend_serving_index(client):
    """Verify that root / serves index.html."""
    res = client.get("/")
    assert res.status_code == 200
    assert b"RoadTwin-GAN" in res.data
    assert b"<!DOCTYPE html>" in res.data


def test_frontend_static_assets(client):
    """Verify that css and js static routes serve properly."""
    css_res = client.get("/css/style.css")
    assert css_res.status_code == 200
    assert "text/css" in css_res.content_type

    js_res = client.get("/js/script.js")
    assert js_res.status_code == 200
    assert "javascript" in js_res.content_type
    assert b"BACKEND_BASE_URL" in js_res.data


def test_api_overview_endpoint(client):
    """Verify /api returns API catalog."""
    res = client.get("/api")
    assert res.status_code == 200
    data = res.get_json()
    assert data["service"] == "RoadTwin-GAN Backend API"
    assert "upload" in data["endpoints"]
    assert "gan_generate" in data["endpoints"]


def test_api_health_endpoint(client):
    """Verify /api/health reports online status and loaded AI models."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["models_loaded"]["gan_generator"] is True
    assert data["models_loaded"]["detector_augmented"] is True


def test_api_upload_and_inspect(client):
    """Verify upload endpoint analyzes pavement distress and returns full metadata."""
    sample_file = ARTIFACTS_DIR / "samples" / "real" / "pothole" / "sample_1.png"
    assert sample_file.exists(), f"Sample file missing: {sample_file}"

    with sample_file.open("rb") as f:
        file_bytes = f.read()

    data = {
        "image": (io.BytesIO(file_bytes), "sample_pothole.png", "image/png"),
    }
    res = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "success"
    assert body["file_info"]["width_px"] > 0
    assert body["ai_integration"]["status"] == "active"

    pred = body["prediction"]
    assert pred["damage_type"] in {"pothole", "crack", "normal"}
    assert pred["confidence"] > 0.5
    assert "annotated_image_base64" in pred
    assert len(pred["bounding_boxes"]) > 0
    assert "recommendation" in pred
    assert "surface_features" in pred


def test_api_gan_generate(client):
    """Verify conditional GAN generates synthetic road surfaces."""
    payload = {"damage_type": "pothole", "count": 2, "seed": 12345}
    res = client.post("/api/gan/generate", json=payload)
    assert res.status_code == 200
    body = res.get_json()
    assert body["status"] == "ok"
    assert len(body["images"]) == 2
    assert "image_base64" in body["images"][0]


def test_api_evaluation_plots(client):
    """Verify all 3 empirical evaluation plots are served correctly."""
    for plot_name in ("metrics_comparison.png", "confusion_matrices.png", "gan_loss_curve.png"):
        res = client.get(f"/api/evaluation/plots/{plot_name}")
        assert res.status_code == 200, f"Plot {plot_name} failed with {res.status_code}"
        assert res.content_type == "image/png"


def test_api_dataset_summary(client):
    """Verify /api/dataset/summary returns augmentation counts."""
    res = client.get("/api/dataset/summary")
    assert res.status_code == 200
    body = res.get_json()
    assert "dataset_summary" in body
    assert body["dataset_summary"]["augmented_train_counts"]["pothole"] == 110


def test_civic_reports_workflow(client):
    """Verify civic report creation, listing, and status updates."""
    create_payload = {
        "location": "Bannerghatta Main Road, KM 4.2",
        "damage_type": "pothole",
        "severity": "High",
        "confidence": 0.89,
        "affected_area_pct": 14.5,
        "notes": "Deep road crater near bus stop."
    }
    create_res = client.post("/api/civic-reports", json=create_payload)
    assert create_res.status_code == 201
    report = create_res.get_json()["report"]
    report_id = report["id"]
    assert report["location"] == create_payload["location"]
    assert report["status"] == "Open"

    # List reports
    list_res = client.get("/api/civic-reports")
    assert list_res.status_code == 200
    assert any(r["id"] == report_id for r in list_res.get_json()["reports"])

    # Update status
    patch_res = client.patch(f"/api/civic-reports/{report_id}", json={"status": "Scheduled"})
    assert patch_res.status_code == 200
    assert patch_res.get_json()["report"]["status"] == "Scheduled"
