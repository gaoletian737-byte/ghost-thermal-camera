"""Build the Hugging Face Space folder and (optionally) upload it.

  python scripts/deploy_space.py --stage-only          # build dist/space/ only, to look at or test
  python scripts/deploy_space.py                       # build and upload to <your user>/ghost-thermal-camera
  python scripts/deploy_space.py --repo NAME/SPACE     # another Space name

Uploading needs `pip install huggingface_hub` and a login with a write token (`huggingface-cli login`).
The folder holds only what the web app needs: app/, static/, the SRNet v5 weights, the Dockerfile,
the Space README and requirements. SRNet's network code is fetched during the Docker build.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist" / "space"
WEIGHTS = "srnet_night12_v5_bestpass.pth"
SKIP = {"__pycache__", "kair", "srnet_arch.py", "haunted_v2.py"}


def stage():
    if DIST.exists():
        shutil.rmtree(DIST)  # dist/ is a build output of this script only
    (DIST / "models").mkdir(parents=True)
    (DIST / "scripts").mkdir()
    shutil.copytree(ROOT / "app", DIST / "app", ignore=lambda d, names: [n for n in names if n in SKIP])
    shutil.copytree(ROOT / "static", DIST / "static")
    shutil.copy2(ROOT / "models" / WEIGHTS, DIST / "models" / WEIGHTS)
    shutil.copy2(ROOT / "scripts" / "fetch_srnet_arch.py", DIST / "scripts" / "fetch_srnet_arch.py")
    for f in ("Dockerfile", "README.md", "requirements-space.txt"):
        shutil.copy2(ROOT / "space" / f, DIST / f)
    shutil.copy2(ROOT / "LICENSE", DIST / "LICENSE")
    n = sum(1 for _ in DIST.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in DIST.rglob("*") if p.is_file()) / 1e6
    print(f"staged {n} files, {size:.1f} MB in {DIST}")


def upload(repo):
    from huggingface_hub import HfApi
    api = HfApi()
    if repo is None:
        repo = f"{api.whoami()['name']}/ghost-thermal-camera"
    api.create_repo(repo, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(DIST), repo_id=repo, repo_type="space",
                      commit_message="Deploy Ghost Thermal Camera")
    print(f"uploaded. Space: https://huggingface.co/spaces/{repo}")
    print(f"app (after the build finishes, ~10 min): https://{repo.replace('/', '-').lower()}.hf.space")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    ap.add_argument("--stage-only", action="store_true")
    a = ap.parse_args()
    stage()
    if not a.stage_only:
        upload(a.repo)
