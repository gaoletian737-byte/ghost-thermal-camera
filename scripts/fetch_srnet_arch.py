"""Download the SRNet network definition from its authors' repository (it is not redistributed here).

SRNet: Bian et al., "A broadband hyperspectral image sensor with high spatio-temporal resolution",
Nature 2024. Code: github.com/YuzheZhang-1999/HyperspecI (architecture/SRNet.py). That repository has
no license file, so this repository does not include the file; this script fetches the exact version
we used (pinned commit, SHA256 checked) into app/srnet_arch.py, which .gitignore keeps out of git.

Run once after cloning (the Dockerfile runs it too):  python scripts/fetch_srnet_arch.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

COMMIT = "3966ecdd68afbcbfb520bc91161599ba3a607d48"
URL = f"https://raw.githubusercontent.com/YuzheZhang-1999/HyperspecI/{COMMIT}/architecture/SRNet.py"
SHA256 = "b5edb91a90fb05a9f560d393ab68b77bbd9b788bfa08c17e7231ed3d6f45c021"
OUT = Path(__file__).resolve().parent.parent / "app" / "srnet_arch.py"


def main():
    if OUT.exists():
        print(f"{OUT} already exists")
        return
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        sys.exit(f"SHA256 mismatch: got {digest}, expected {SHA256}")
    header = f"# Downloaded unchanged from {URL} by scripts/fetch_srnet_arch.py (not redistributed).\n"
    OUT.write_bytes(header.encode() + data)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
