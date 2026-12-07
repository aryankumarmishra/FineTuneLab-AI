FROM node:22-bookworm-slim AS ui
WORKDIR /ui
COPY frontend/package*.json ./
RUN --mount=type=secret,id=build_ca,target=/run/build-ca.pem,required=false if [ -f /run/build-ca.pem ]; then export NODE_EXTRA_CA_CERTS=/run/build-ca.pem; fi; npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ARG PROFILE=recorded
ENV PYTHONUNBUFFERED=1 HF_HOME=/data/huggingface INFERENCE_MODE=${PROFILE} PORT=7860 SQLITE_PATH=/data/workspace.sqlite
WORKDIR /app
COPY requirements*.txt ./
RUN --mount=type=secret,id=build_ca,target=/run/build-ca.pem,required=false if [ -f /run/build-ca.pem ]; then export PIP_CERT=/run/build-ca.pem; fi; pip install --no-cache-dir -r requirements.txt && \
    if [ "$PROFILE" = live ]; then pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-ml.txt; fi
RUN useradd -m -u 1000 lab && mkdir -p /data && chown lab:lab /data
COPY --chown=lab:lab . .
COPY --from=ui --chown=lab:lab /ui/dist frontend/dist
USER lab
EXPOSE 7860
HEALTHCHECK --interval=30s --start-period=15s CMD python -c "import os,urllib.request;urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','7860')+'/api/health', timeout=5)"
CMD ["sh","-c","exec uvicorn backend.main:app --host 0.0.0.0 --port \"$PORT\" --workers 1"]
