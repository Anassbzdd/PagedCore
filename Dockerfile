FROM ghcr.io/astral-sh/uv:0.11.27@sha256:4d01caf3b22dfd11003455e2e68153da08c4ee1fa54fdbd166c6282d22693419 AS uv
FROM python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3

# The locked cu126 wheels supply the CUDA user-space libraries.
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=bind,target=/build,rw \
    UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --project /build --frozen \
    --extra cuda --no-default-groups --no-editable --no-python-downloads --no-cache

RUN groupadd --gid 10001 pagedcore \
    && useradd --uid 10001 --gid pagedcore --create-home pagedcore \
    && install -d -o pagedcore -g pagedcore /var/cache/huggingface

ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/var/cache/huggingface \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER pagedcore
WORKDIR /home/pagedcore
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=120s \
    CMD ["python", "-c", "from http.client import HTTPConnection; connection = HTTPConnection('127.0.0.1', 8000, timeout=2); connection.request('GET', '/readyz'); raise SystemExit(0 if connection.getresponse().status == 200 else 1)"]

CMD ["pagedcore", "serve", "--host", "0.0.0.0"]
