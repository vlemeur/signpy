FROM ghcr.io/astral-sh/uv:0.11.7 AS uv
FROM python:3.14-slim

COPY --from=uv /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY signpy ./signpy
RUN uv sync --locked --no-dev

ENV PATH="/app/.venv/bin:$PATH"
ENV SIGNPY_HOST=0.0.0.0 SIGNPY_PORT=7860
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/')"
ENTRYPOINT ["python", "-m", "signpy.app.web"]
