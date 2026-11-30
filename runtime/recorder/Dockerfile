ARG BASE=ghcr.io/astral-sh/uv:python3.13-bookworm-slim
FROM ${BASE}
ARG RECORDER_UID
ARG RECORDER_GID
WORKDIR /opt/worker
COPY modellab ./modellab
RUN mkdir -p /exchange /captures /run/recorder && chown "${RECORDER_UID}:${RECORDER_GID}" /exchange && chmod 700 /exchange
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
USER ${RECORDER_UID}:${RECORDER_GID}
ENTRYPOINT ["python", "-m", "modellab.recorder.worker"]
