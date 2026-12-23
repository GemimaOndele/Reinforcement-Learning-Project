"""Gallery assets and pixel transformations must remain real, deterministic, and bounded."""
from io import BytesIO

import pytest
pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient
from PIL import Image, ImageChops

from webapp.api import app


def test_gallery_scenarios(monkeypatch):
    monkeypatch.delenv("INTEL_ROOT", raising=False)
    client = TestClient(app)
    metadata = client.get("/api/gallery")
    assert metadata.status_code == 200
    gallery = metadata.json()
    assert len(gallery["images"]) == 6
    assert {s["id"] for s in gallery["scenarios"]} >= {"original", "blur", "bright", "noise", "contrast", "dark", "occlusion", "jpeg"}
    for sample in gallery["images"]:
        assert sample["expected"] is None  # synthetic demonstration is not labelled test evidence
        original = client.get(sample["url"])
        assert original.status_code == 200
        assert original.headers["content-type"] == "image/png"
        source = Image.open(BytesIO(original.content)).convert("RGB")
        for scenario in gallery["scenarios"]:
            url = sample["url"] + "?scenario=" + scenario["id"]
            transformed = client.get(url)
            assert transformed.status_code == 200
            assert client.get(url).content == transformed.content
            pixels = Image.open(BytesIO(transformed.content)).convert("RGB")
            assert pixels.size == source.size
            if scenario["id"] != "original":
                assert ImageChops.difference(source, pixels).getbbox() is not None
    assert client.get("/api/gallery/not-present").status_code == 404
    assert client.get("/api/gallery/forest?scenario=unsupported").status_code == 422


def test_optional_intel_samples(monkeypatch, tmp_path):
    folder = tmp_path / "seg_test" / "seg_test" / "forest"
    folder.mkdir(parents=True)
    Image.new("RGB", (20, 20), "green").save(folder / "100.jpg")
    monkeypatch.setenv("INTEL_ROOT", str(tmp_path))
    response = TestClient(app).get("/api/gallery")
    official = next(x for x in response.json()["images"] if x["id"] == "intel-forest")
    assert official["expected"] == "forest"
    assert TestClient(app).get(official["url"]).status_code == 200
