FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim@sha256:531f855bda2c73cd6ef67d56b733b357cea384185b3022bd09f05e002cd144ca
WORKDIR /lesson
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY worker.py /lesson/worker.py
USER 65534:65534
WORKDIR /tmp
ENTRYPOINT ["/usr/bin/timeout","--kill-after=2","180","/lesson/.venv/bin/python","-I","-u","/lesson/worker.py"]
