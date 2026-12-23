FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv /uv /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --locked

COPY src ./src

COPY data ./data

RUN sed -i 's/API_HOST: str = "127.0.0.1"/API_HOST: str = "0.0.0.0"/' src/shared/defaults.py && grep -q 'API_HOST: str = "0.0.0.0"' src/shared/defaults.py

CMD ["uv", "run", "--locked", "python", "-m", "src.api.server"]