import pytest
from fastapi.testclient import TestClient

from app import main
from tests.conftest import png_bytes


@pytest.fixture
def client(fake_predictor):
    main.app.state.predictor = fake_predictor
    with TestClient(main.app) as c:
        yield c
    main.app.state.predictor = None


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_genres(client):
    assert len(client.get("/genres").json()["genres"]) == 20


def test_model_info(client):
    body = client.get("/model").json()
    assert body["name"] == "fake" and body["num_classes"] == 20 and body["test_top1"] == 0.5


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<title>Guess the genre from the cover</title>" in r.text


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_predict(client, fmt):
    r = client.post("/predict", files={"file": ("x", png_bytes(fmt=fmt), "image/whatever")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["top5"]) == 5 and len(body["all_scores"]) == 20
    assert body["genre"] == body["top5"][0]["genre"]
    assert body["confidence"] == max(body["all_scores"].values())


def test_predict_rejects_non_image(client):
    r = client.post("/predict", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_predict_rejects_oversize(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    r = client.post("/predict", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 413
