"""Content of the api container: its data and its libraries."""

import json
import subprocess
from collections.abc import Callable
from typing import Any

Command = Callable[..., subprocess.CompletedProcess[str]]


def test_data_does_not_come_from_a_volume(command: Command) -> None:
    """Source: definition, Docker data (COPY, no volume), outputs 1."""
    container: str = command(
        "docker", "compose", "ps", "-q", "api"
    ).stdout.strip()
    mounts: list[dict[str, Any]] = json.loads(
        command(
            "docker", "inspect", "-f", "{{json .Mounts}}", container
        ).stdout
    )
    places: list[str] = [mount["Destination"] for mount in mounts]
    assert not [
        place for place in places
        if place == "/app" or f"{place}/".startswith("/app/data/")
    ]


def test_torch_is_cpu_only(command: Command) -> None:
    """Source: definition (torch CPU only on Linux), constraints 18."""
    found: str = command(
        "docker", "compose", "exec", "-T", "api",
        "find", "/", "-name", "libtorch_*.so", "-not", "-path", "/proc/*",
        timeout=300,
    ).stdout
    assert "libtorch_cpu.so" in found
    assert "libtorch_cuda.so" not in found
