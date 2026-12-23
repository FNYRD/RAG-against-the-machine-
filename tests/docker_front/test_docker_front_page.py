"""Ports of the two containers and files that the front container serves."""

import re
import subprocess
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin

import pytest

PAGE_URL: str = "http://localhost:5173"
Curl = Callable[..., dict[str, Any]]
Command = Callable[..., subprocess.CompletedProcess[str]]


@pytest.mark.parametrize(
    ("service", "address"),
    [("api", "127.0.0.1:1024"), ("front", "127.0.0.1:5173")],
)
def test_publishes_only_on_host_loopback(
    command: Command, service: str, address: str
) -> None:
    """Source: acceptance MUST NOT 1, outputs 2, prohibitions 6."""
    container: str = command(
        "docker", "compose", "ps", "-q", service
    ).stdout.strip()
    lines: list[str] = command(
        "docker", "port", container
    ).stdout.strip().splitlines()
    published: set[str] = {line.split(" -> ")[1] for line in lines}
    assert published == {address}


def test_page_answers_200_with_html(curl: Curl) -> None:
    """Source: outputs 3, GET /."""
    response: dict[str, Any] = curl(f"{PAGE_URL}/")
    assert response["status"] == 200
    assert response["headers"]["content-type"].startswith("text/html")


def test_intro_video_answers_200_as_mp4(curl: Curl) -> None:
    """Source: outputs 3, GET /intro.mp4.

    A server that falls back to the page for a missing file also answers 200,
    so the type and the mp4 mark of the body are checked.
    """
    response: dict[str, Any] = curl(f"{PAGE_URL}/intro.mp4")
    assert response["status"] == 200
    assert response["headers"]["content-type"] == "video/mp4"
    assert response["body"][4:8] == b"ftyp"


def test_background_photo_is_an_image(curl: Curl) -> None:
    """Source: definition, page background photo frontend/public/bg_rag.png."""
    response: dict[str, Any] = curl(f"{PAGE_URL}/bg_rag.png")
    assert response["status"] == 200
    assert response["headers"]["content-type"].startswith("image/")


def test_page_files_load_from_the_front_container(curl: Curl) -> None:
    """Source: definition, delivers the dockerized frontend."""
    page: str = curl(f"{PAGE_URL}/")["body"].decode()
    scripts: list[str] = re.findall(r'<script[^>]*src="([^"]+)"', page)
    assert scripts, "the page loads no script, so there is no chat"
    source: str
    for source in scripts:
        response: dict[str, Any] = curl(urljoin(f"{PAGE_URL}/", source))
        assert response["status"] == 200
        assert "javascript" in response["headers"]["content-type"]


def test_page_does_not_load_fonts_from_internet(curl: Curl) -> None:
    """Source: definition, Sora and Inter are stored inside the project."""
    page: str = curl(f"{PAGE_URL}/")["body"].decode()
    links: list[str] = re.findall(r'(?:src|href)="([^"]+)"', page)
    texts: list[str] = [page]
    link: str
    for link in links:
        if not link.startswith(("http:", "https:", "//", "data:")):
            url: str = urljoin(f"{PAGE_URL}/", link)
            texts.append(curl(url)["body"].decode(errors="ignore"))
    text: str
    for text in texts:
        assert "fonts.googleapis.com" not in text
        assert "fonts.gstatic.com" not in text
