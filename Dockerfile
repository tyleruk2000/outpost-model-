FROM node:24-bookworm-slim AS web-build
WORKDIR /app
RUN npm install --global pnpm@9.15.9
COPY web/package.json web/pnpm-lock.yaml ./web/
RUN pnpm --dir web install --frozen-lockfile

# The web app bundles local guides, images and the source files they link to.
COPY README.md CONTRIBUTING.md THIRD-PARTY.md LICENSE compose.yaml ./
COPY docs ./docs
COPY examples ./examples
COPY exercises ./exercises
COPY scripts ./scripts
COPY runtime/gpt2_product ./runtime/gpt2_product
COPY runtime/recorder ./runtime/recorder
COPY runtime/chat_tuning/README.md ./runtime/chat_tuning/README.md
COPY runtime/chat_tuning_device/README.md ./runtime/chat_tuning_device/README.md
COPY runtime/chat_notes/README.md ./runtime/chat_notes/README.md
COPY runtime/hub_models/README.md runtime/hub_models/measurement.json ./runtime/hub_models/
COPY runtime/mistral_lora/README.md ./runtime/mistral_lora/README.md
COPY server/modellab ./server/modellab
COPY server/tests/test_kinds.py server/tests/test_examples.py server/tests/test_recorder_proxy.py \
     server/tests/test_knowledge_example.py server/tests/test_changed_note_experiment.py ./server/tests/
# `pnpm build` type-checks the web's tests too, and one reads this fixture.
COPY server/tests/fixtures/course_run_choice.json server/tests/fixtures/evaluation_spike_endings.json ./server/tests/fixtures/
COPY web ./web
RUN pnpm --dir web build

FROM python:3.13-slim-bookworm AS python-base

FROM python-base AS server-build
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy
WORKDIR /app/server
COPY server/pyproject.toml server/uv.lock ./
ARG PYTORCH_WHEELS=cpu

# CUDA uses the same Torch release and replaces only the CPU wheel selection.
# The exact CUDA version suffix makes a fallback to CPU wheels a build error.
RUN if [ "$PYTORCH_WHEELS" = "cpu" ]; then \
        uv sync --locked --no-dev --no-install-project; \
    else \
        uv sync --locked --no-dev --no-install-project --no-install-package torch && \
        torch_release="$(python -c 'import tomllib; lock = tomllib.load(open("uv.lock", "rb")); print(next(p["version"].removesuffix("+cpu") for p in lock["package"] if p["name"] == "torch" and p["version"].endswith("+cpu")))')" && \
        uv pip install --no-config --python /opt/venv/bin/python \
            --index "https://download.pytorch.org/whl/$PYTORCH_WHEELS" "torch==$torch_release+$PYTORCH_WHEELS" && \
        /opt/venv/bin/python -c 'import torch; assert torch.version.cuda, "PyTorch must be built with CUDA"'; \
    fi
COPY server/modellab ./modellab
RUN uv pip install --python /opt/venv/bin/python --no-deps --editable .

FROM python-base AS runtime
ENV PATH="/opt/venv/bin:$PATH" \
    MODELLAB_DATA=/data \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /app/server
RUN groupadd --gid 10001 modellab && \
    useradd --uid 10001 --gid modellab --create-home modellab && \
    install -d -o modellab -g modellab /data
COPY --from=server-build /opt/venv /opt/venv
COPY --from=server-build /app/server/modellab ./modellab
# The commit this image was built from, as `git archive` would write it, so the lab can
# report it (server/modellab/version.py): LAB_COMMIT=$(git rev-parse HEAD) docker compose build
ARG LAB_COMMIT=
RUN if [ -n "$LAB_COMMIT" ]; then printf '%s\n' "$LAB_COMMIT" > modellab/_archive_commit.txt; fi
COPY --from=web-build /app/web/dist /app/web/dist
# The server checks the GPT-2 product policy at start-up.
COPY runtime/gpt2_product /app/runtime/gpt2_product
COPY LICENSE /app/LICENSE

USER modellab
VOLUME ["/data"]
EXPOSE 8321
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s \
    CMD ["python", "-c", "import http.client, os; connection = http.client.HTTPConnection('127.0.0.1', int(os.getenv('PORT', '').strip() or '8321'), timeout=2); connection.request('GET', '/api/system'); raise SystemExit(connection.getresponse().status != 200)"]
STOPSIGNAL SIGTERM
ENTRYPOINT ["python", "-m", "modellab"]
