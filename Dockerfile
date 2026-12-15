# vodcut server: FastAPI + async worker + Streamable HTTP MCP. Headless, CPU-only by default.
FROM python:3.11-slim-bookworm

ARG WHISPER_PRELOAD=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VODCUT_DATA_DIR=/data \
    VODCUT_HOST=0.0.0.0 \
    VODCUT_PORT=8000 \
    HF_HOME=/data/hf-cache

# Debian's ffmpeg is built with librubberband (voice FX) and libx264 (final renders).
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg librubberband2 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && ffmpeg -hide_banner -filters | grep -q rubberband \
    && ffmpeg -hide_banner -encoders | grep -q libx264

WORKDIR /app
COPY pyproject.toml README.md ./
COPY assets ./assets
COPY src ./src
RUN pip install ".[server,whisper,s3]" \
    && python -c "from vodcut.media.captions import resolve_font_path as r; p=r(); assert p and p.name=='Anton-Regular.ttf', p; print('font:', p)"

RUN useradd --create-home --uid 1000 vodcut && mkdir -p /data && chown vodcut:vodcut /data
USER vodcut

# Optionally bake a Whisper model into the image: --build-arg WHISPER_PRELOAD=small.en
RUN if [ -n "$WHISPER_PRELOAD" ]; then \
      python -c "from faster_whisper import WhisperModel; WhisperModel('$WHISPER_PRELOAD', device='cpu', compute_type='int8')"; \
    fi

VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["vodcut", "serve"]
