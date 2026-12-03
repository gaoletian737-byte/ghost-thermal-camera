---
inclusion: always
---

# Tech stack and conventions

- Python 3.12. NumPy, PyTorch, h5py, scikit-image, FastAPI, uvicorn. Tests: pytest + hypothesis.
- Front end: one static HTML page with plain JS and CSS. No build step, no framework.
- Arrays: NumPy uses `(H, W, C)`; Torch uses `(1, C, H, W)`. Convert only at the boundary in `dip.py`.
- Use CUDA when available, else CPU. Never hard-code a GPU.
- Bind local servers to `127.0.0.1` only.
- Keep large data out of git: `data/` is ignored, except `data/README.md`.
- Never put `.kiro/` in `.gitignore`.
- Run `pytest -q` before saying a task is done.
