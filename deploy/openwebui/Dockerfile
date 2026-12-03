FROM ghcr.io/open-webui/open-webui:v0.13.5-slim

COPY assets/tonai /opt/tonai/assets/tonai
COPY deploy/openwebui/branding.py deploy/openwebui/branded_app.py deploy/openwebui/docker_entrypoint.py /opt/tonai/deploy/openwebui/
ENV PYTHONPATH=/opt/tonai:/app/backend \
    TONAI_FRONTEND_SOURCE=/app/build \
    TONAI_BRANDING_DIR=/app/backend/data/tonai-branding \
    DATA_DIR=/app/backend/data \
    STATIC_DIR=/app/backend/data/tonai-branding/static \
    USE_SLIM_DOCKER=true \
    WEBUI_NAME="TonAI GPTs"
WORKDIR /app/backend
ENTRYPOINT ["python", "/opt/tonai/deploy/openwebui/docker_entrypoint.py"]
