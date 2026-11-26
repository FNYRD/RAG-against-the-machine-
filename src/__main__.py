"""Cli: entry of uv run python -m src <command>, with Python Fire."""


class Cli:
    """Receives the command and its arguments, fills defaults from shared and
    calls the service, delivers the result on stdout and the exit code.
    """
