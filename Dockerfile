# Keep the validated Python major/minor version.
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache \
    TMPDIR=/tmp \
    APP_DATA_DIR=/data \
    APP_AUDIT_LOG_PATH=/data/sql_audit.log \
    LOG_FORMAT=json

# Preserve the dependency layer when only application code changes.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Run as a dedicated unprivileged user.
RUN groupadd --system --gid 10001 appgroup \
    && useradd --system --uid 10001 --gid appgroup --no-create-home appuser \
    && mkdir -p /data \
    && chown -R appuser:appgroup /data /app

# Copy only runtime modules and initialization scripts.
# Configuration is injected at runtime; persistent databases live in /data.
COPY --chown=appuser:appgroup app/ ./app/
COPY --chown=appuser:appgroup scripts/__init__.py scripts/init_demo_db.py scripts/init_knowledge.py ./scripts/
COPY --chown=appuser:appgroup data/knowledge/ ./data/knowledge/

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; opener=urllib.request.build_opener(urllib.request.ProxyHandler({})); opener.open('http://127.0.0.1:8000/health/live', timeout=2)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
