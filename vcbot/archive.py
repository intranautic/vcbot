"""Discover local recording sessions without requiring a Discord voice connection."""

import argparse
import re
from dataclasses import dataclass
from datetime import date, datetime
from heapq import nlargest
from pathlib import Path

from .files import atomic_write_text

SESSION_ID = re.compile(r"([0-9]{8}T[0-9]{6}Z)-([0-9]{1,20})-[a-z0-9_]+")
STATUS_FILE = "status"
AUDIO_ONLY_MARKER = "audio-only"


@dataclass(frozen=True, slots=True)
class Session:
    directory: Path
    channel_id: int
    started: datetime
    status: str
    audio_only: bool

    @property
    def transcript(self):
        return None if self.audio_only else self.directory / "transcript.txt"


def write_status(directory, status):
    atomic_write_text(directory / STATUS_FILE, status + "\n", encoding="ascii")


def _read_session(directory):
    match = SESSION_ID.fullmatch(directory.name)
    if not match or directory.is_symlink():
        return None
    stamp, channel = match.groups()
    try:
        started = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ")
    except ValueError:
        return None
    audio_only = (directory / AUDIO_ONLY_MARKER).is_file()
    transcript = directory / "transcript.txt"
    if not audio_only and (transcript.is_symlink() or not transcript.is_file()):
        return None
    marker = directory / STATUS_FILE
    try:
        status = marker.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        status = "archived"
    except (OSError, UnicodeError):
        status = "unknown"
    if status not in ("active", "complete", "partial", "failed", "archived"):
        status = "unknown"
    return Session(directory, int(channel), started, status, audio_only)


def _matching_sessions(root, channel, speaker, since):
    for directory in root.iterdir():
        session = _read_session(directory)
        if session is None or (channel is not None and session.channel_id != channel):
            continue
        if since is not None and session.started.date() < since:
            continue
        if speaker is not None and not (directory / f"{speaker}.wav").is_file():
            continue
        yield session


def list_sessions(root, *, channel=None, speaker=None, since=None, limit=20):
    sessions = _matching_sessions(root, channel, speaker, since)
    try:
        return nlargest(limit, sessions, key=lambda session: (session.started, session.directory.name))
    except FileNotFoundError:
        return []


def find_session(root, session_id):
    if not SESSION_ID.fullmatch(session_id):
        return None
    return _read_session(root / session_id)


class _SessionParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _discord_id(value):
    if not re.fullmatch(r"[0-9]{1,20}", value) or int(value) == 0:
        raise argparse.ArgumentTypeError("expected a positive Discord ID")
    return int(value)


def parse_listing(args):
    parser = _SessionParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--channel", type=_discord_id)
    parser.add_argument("--speaker", type=_discord_id)
    parser.add_argument("--since", type=date.fromisoformat)
    parser.add_argument("--limit", type=int, default=20)
    filters = vars(parser.parse_args(args))
    if not 1 <= filters["limit"] <= 100:
        raise ValueError("--limit must be between 1 and 100")
    return filters
