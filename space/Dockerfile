# Hugging Face Space (Docker SDK, free CPU). Built by the Space from the folder scripts/deploy_space.py uploads.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=2
WORKDIR /home/user/app

COPY requirements-space.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements-space.txt

COPY app app
COPY static static
COPY models models
COPY scripts/fetch_srnet_arch.py scripts/fetch_srnet_arch.py
# SRNet's network definition is downloaded from its authors' repository (pinned, SHA256 checked).
RUN python scripts/fetch_srnet_arch.py

RUN useradd -m -u 1000 user && chown -R user /home/user
USER user
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
