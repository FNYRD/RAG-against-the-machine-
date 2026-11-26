"""Logs: one JSON Lines file per run, each event also on stderr."""


class RunLog:
    """Receives the log folder once and each event, validates and appends it to
    the run file and to stderr, delivers the confirmation or the run file
    path.
    """
