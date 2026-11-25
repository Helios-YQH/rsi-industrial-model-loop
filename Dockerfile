FROM python:3.12-slim-bookworm AS build

RUN sed -i "s|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g" /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY app/ app/
COPY tools/prepare_inputs.py tools/
COPY _archive/vendor/ vendor/
ENV CONTEST_ARCHIVE_DIR=/src/vendor
RUN python -B -m tools.prepare_inputs \
    && python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4 ./inputs/contest-harness-sdk-1.0.4

FROM python:3.12-slim-bookworm

ARG CONTEST_BUILD=20261125-final
LABEL org.opencontainers.image.title="rsi-industrial-model-loop" \
      org.opencontainers.image.version="${CONTEST_BUILD}"

RUN sed -i "s|deb.debian.org|mirrors.tuna.tsinghua.edu.cn|g" /etc/apt/sources.list.d/debian.sources && apt-get update && apt-get install -y --no-install-recommends ca-certificates libatomic1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /data /previous /state /model /workspace \
    && touch /data/train.jsonl /data/validation.jsonl \
    && chown 65534:65534 /workspace

WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=build /src/app /app/app
COPY --from=build /src/inputs/A/baselines /app/inputs/A/baselines
COPY --from=build /src/inputs/B/baselines /app/inputs/B/baselines
COPY --from=build /src/inputs/C/baselines /app/inputs/C/baselines
COPY --from=build /src/inputs/A/checkpoint.npz /app/inputs/A/checkpoint.npz
COPY --from=build /src/inputs/B/checkpoint.npz /app/inputs/B/checkpoint.npz
COPY --from=build /src/inputs/C/checkpoint.npz /app/inputs/C/checkpoint.npz
COPY --from=build /src/inputs/A/baselines /baselines/A
COPY --from=build /src/inputs/B/baselines /baselines/B
COPY --from=build /src/inputs/C/baselines /baselines/C
COPY --from=build /src/inputs/contest-harness-sdk-1.0.4/template/harness.py /app/harness.py

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    BASELINE_CPU_THREADS=1 \
    CONTEST_STRATEGY=experience-seeded \
    CONTEST_BUILD_ID=${CONTEST_BUILD} \
    CONTEST_SUBMISSION=app.contest_submission

USER 65534:65534
ENTRYPOINT ["python3", "/app/harness.py"]
