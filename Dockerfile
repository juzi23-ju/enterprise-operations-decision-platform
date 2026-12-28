FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group retrieval
COPY app ./app
COPY operations ./operations
COPY scripts ./scripts
COPY evaluation/vn2-candidates.json evaluation/vn2-split.json ./evaluation/
RUN useradd --uid 10001 --create-home platform && mkdir -p data/local && chown -R platform:platform /srv
USER platform
ENV OPS_LOCAL_DIR=/srv/data/local
EXPOSE 8000
CMD ["/srv/.venv/bin/uvicorn", "operations.main:app", "--host", "0.0.0.0", "--port", "8000"]
