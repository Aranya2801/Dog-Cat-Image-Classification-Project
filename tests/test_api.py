import io

from fastapi.testclient import TestClient
from PIL import Image

from dogcat import api


def _client(monkeypatch, run):
    monkeypatch.setenv("DOGCAT_RUN", str(run))
    api._predictor = None
    return TestClient(api.app)


def test_predict_returns_probabilities(monkeypatch, small_run):
    c = _client(monkeypatch, small_run)
    buf = io.BytesIO()
    Image.new("RGB", (120, 90), (10, 200, 30)).save(buf, "PNG")
    r = c.post("/predict", files={"file": ("x.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in ("cat", "dog")
    assert abs(body["p_cat"] + body["p_dog"] - 1) < 1e-5


def test_rejects_non_image(monkeypatch, small_run):
    c = _client(monkeypatch, small_run)
    r = c.post("/predict", files={"file": ("notes.txt", b"not an image", "text/plain")})
    assert r.status_code == 400
