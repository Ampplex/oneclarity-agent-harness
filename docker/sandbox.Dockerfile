FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ripgrep \
    procps \
    coreutils \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir pytest

RUN useradd -m -u 1000 agent && mkdir -p /workspace && chown agent:agent /workspace

USER agent
WORKDIR /workspace

CMD ["sleep", "infinity"]
