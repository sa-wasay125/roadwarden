# RoadWarden: web API and control room. No PyTorch, no Ultralytics (AGPL) inside.
#   docker compose up --build            (see docker-compose.yml)
# Plate reading needs EasyOCR and PyTorch (about 1 GB more): docker compose build --build-arg OCR=1
ARG BASE=python:3.12-slim
FROM ${BASE} AS build
ARG OCR=0
WORKDIR /src
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN if [ "$OCR" = 1 ]; then \
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install "easyocr>=1.7"; fi
COPY pyproject.toml README.md LICENSE ./
COPY roadwarden roadwarden
# imageio-ffmpeg brings a self-contained FFmpeg program for writing evidence clips
RUN pip install ".[onnx,fast,api,ui]" imageio-ffmpeg && \
    ln -s "$(python -c 'import imageio_ffmpeg as f; print(f.get_ffmpeg_exe())')" /venv/bin/ffmpeg
RUN if [ "$OCR" = 1 ]; then EASYOCR_MODULE_PATH=/venv/ocr python -c "import easyocr; easyocr.Reader(['en'], gpu=False)"; \
    else mkdir -p /venv/ocr; fi

FROM ${BASE}
RUN useradd --uid 10001 --create-home warden && mkdir -p /data/runs && chown -R warden /data
COPY --from=build /venv /venv
WORKDIR /app
COPY configs configs
COPY weights/dfine_s.onnx weights/helmet_cls.onnx weights/plate_det.onnx weights/README.md weights/
COPY LICENSE ./
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 EASYOCR_MODULE_PATH=/venv/ocr HOME=/tmp
USER warden
VOLUME /data/runs
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["roadwarden", "serve", "--host", "0.0.0.0", "--port", "8000", "--runs", "/data/runs"]
