"""Path finder: lists the .py, .md and .txt files of the raw folder."""

import os
from typing import List, Tuple

from src.shared.defaults import INDEXED_EXTENSIONS
from src.shared.models import FindPathsInput


def find_paths(data: FindPathsInput) -> Tuple[List[str], List[str]]:
    """List the files to index and the folders that cannot be read.

    No file is opened.

    Args:
        data: The raw folder to walk, with all its subfolders.

    Returns:
        Two sorted lists of paths relative to the current folder: the files
        whose name ends in an indexed extension, and the folders without
        read permission.

    Raises:
        FileNotFoundError: If no file to index is found.
    """
    errors: List[OSError] = []
    paths: List[str] = sorted(
        os.path.relpath(os.path.join(folder, name))
        for folder, _, names in os.walk(data.raw_dir, onerror=errors.append)
        for name in names
        if name.endswith(INDEXED_EXTENSIONS)
    )
    non_permission_dir: List[str] = sorted(
        os.path.relpath(error.filename)
        for error in errors
        if isinstance(error, PermissionError)
    )
    if not paths:
        message: str = f"{data.raw_dir} not found or empty"
        if non_permission_dir:
            message += f" (no permission: {', '.join(non_permission_dir)})"
        raise FileNotFoundError(message)
    return paths, non_permission_dir
