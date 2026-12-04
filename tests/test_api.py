"""API test: encode, start a seance, read SSE until done, then fetch bands and a spectrum."""
import json

import pytest
from fastapi.testclient import TestClient

from app import main


@pytest.fixture()
def client():
    return TestClient(main.app)


def _events(client, sid):
    out, kind = [], None
    with client.stream("GET", f"/api/seance/{sid}/events") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                out.append((kind, json.loads(line[6:])))
    return out


def _encode(client, crop=(0, 0, 32, 32), engine="dip"):
    r = client.post("/api/encode", json={"scene_id": "synthetic", "crop": list(crop), "seed": 7,
                                         "engine": engine})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.skipif(not main.srnet.available(), reason="SRNet weights not installed")
def test_srnet_seance(client):
    enc = _encode(client, crop=(0, 0, 64, 64), engine="srnet")
    assert enc["engine"] == "srnet"
    sid = client.post("/api/seance", json={"token": enc["token"]}).json()["seance_id"]
    ev = _events(client, sid)
    assert [k for k, _ in ev] == ["progress", "done"]
    done = ev[-1][1]
    assert done["settings"]["engine"] == "srnet" and len(done["band_psnr_db"]) == 12
    assert 0.0 <= done["ssim"] <= 1.0


def test_scenes_lists_synthetic(client):
    r = client.get("/api/scenes").json()
    assert any(s["id"] == "synthetic" for s in r["scenes"])
    assert all(s["path"] is None for s in r["scenes"])  # never leak local paths


def test_full_seance(client):
    enc = _encode(client)
    assert enc["shape"] == [32, 32, 12] and enc["snapshot_png"]
    r = client.post("/api/seance", json={"token": enc["token"], "iterations": 20, "report_every": 5})
    assert r.status_code == 200, r.text
    sid = r.json()["seance_id"]

    ev = _events(client, sid)
    kinds = [k for k, _ in ev]
    assert kinds.count("progress") >= 3 and kinds[-1] == "done"
    done = ev[-1][1]
    assert len(done["band_psnr_db"]) == 12 and done["settings"]["mask_seed"] == 7
    assert done["iterations_run"] == 20

    for kind in ("true", "pred"):
        b = client.get(f"/api/seance/{sid}/band/3", params={"kind": kind})
        assert b.status_code == 200 and b.content[:4] == b"\x89PNG"
    sp = client.get(f"/api/seance/{sid}/spectrum", params={"x": 5, "y": 6}).json()
    assert len(sp["true"]) == len(sp["pred"]) == 12


def test_bad_crop_is_422(client):
    r = client.post("/api/encode", json={"scene_id": "synthetic", "crop": [0, 0, 30, 32]})
    assert r.status_code == 422 and "multiples of 4" in r.json()["detail"]


def test_second_seance_is_409_and_banish_works(client):
    enc = _encode(client)
    sid = client.post("/api/seance", json={"token": enc["token"], "iterations": 5000}).json()["seance_id"]
    r = client.post("/api/seance", json={"token": enc["token"]})
    assert r.status_code == 409
    assert client.post(f"/api/seance/{sid}/banish").status_code == 202
    assert _events(client, sid)[-1][0] == "cancelled"


def test_unknown_scene_404(client):
    r = client.post("/api/encode", json={"scene_id": "nope", "crop": [0, 0, 32, 32]})
    assert r.status_code == 404
