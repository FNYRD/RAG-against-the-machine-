"""Storekeeper: loads, keeps in memory, saves and activates index versions."""


class Storekeeper:
    """Receives the processed folder (and a new version to save), loads,
    activates or saves and verifies it, delivers the active version, its
    name or an error.
    """
