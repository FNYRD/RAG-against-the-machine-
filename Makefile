.PHONY: install run debug server clean lint lint-strict index

install:
	uv sync
	uv run python -c "from sentence_transformers import SentenceTransformer; from transformers import AutoModelForCausalLM, AutoTokenizer; from src.shared.defaults import EMBEDDING_MODEL, GENERATION_MODEL; SentenceTransformer(EMBEDDING_MODEL); AutoTokenizer.from_pretrained(GENERATION_MODEL); AutoModelForCausalLM.from_pretrained(GENERATION_MODEL)"

run:
	uv run python -m src $(SERVICE)

index:
	uv run python -m src index

debug:
	uv run python -m pdb -m src $(SERVICE)

server:
	uv run python -m src.api.server $(if $(PORT),--port $(PORT),)

kill:
	lsof -nP -t -iTCP:$(PORT) -sTCP:LISTEN | xargs kill

docker:
	curl -fsSL https://get.docker.com/rootless | sh

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache -o -name .pytest_cache -o -path ./logs \) -not -path "./.venv/*" -prune -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
