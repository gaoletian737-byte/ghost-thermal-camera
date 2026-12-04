"""Night demo API: capture -> seance -> objects, score, spectrum (app/night_api.py)."""
import pytest
from fastapi.testclient import TestClient

from app import night_api
from app.main import app

pytestmark = pytest.mark.skipif(not night_api.WEIGHTS.is_file(), reason="SRNet v5 weights not installed")
client = TestClient(app)


def test_scenes_list_has_the_demo_scene():
    r = client.get("/api/night/scenes")
    assert r.status_code == 200
    ids = [s["id"] for s in r.json()["scenes"]]
    assert ids[0] == "demo" and len(r.json()["wavelengths_um"]) == 12


def test_capture_seance_finds_fire_embers_and_ghost_fire_on_the_demo_scene():
    cap = client.post("/api/night/capture", json={"scene_id": "demo", "mask_seed": 100})
    assert cap.status_code == 200
    tok = cap.json()["token"]
    assert cap.json()["snapshot_png"].startswith("data:image/png;base64,")
    res = client.post("/api/night/seance", json={"token": tok})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["score"]["PASS"], body["score"]
    kinds = {o["kind"] for o in body["objects"]}
    assert {"flame", "embers", "ghostfire"} <= kinds
    assert len(body["bands_decoded"]) == 12
    sp = client.get("/api/night/spectrum", params={"token": tok, "x": 100, "y": 100}).json()
    assert len(sp["true"]) == 12 and len(sp["decoded"]) == 12


def test_unknown_scene_and_bad_new_seed_are_refused():
    assert client.post("/api/night/capture", json={"scene_id": "nope"}).status_code == 404
    assert client.post("/api/night/capture", json={"scene_id": "new5001"}).status_code == 422
