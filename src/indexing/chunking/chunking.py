"""Chunking: reads each file, compares hashes and cuts only new or changed
files.
"""


class Chunking:
    """Receives the list of paths and the previous version, copies unchanged
    chunks or cuts the file, delivers the full dict and the new or changed
    dict.
    """
