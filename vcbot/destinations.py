"""Discord voice destination access and persistent bookmarks."""

import json
import re

import discord

from . import config
from .files import atomic_write_text


def joinable_voice_channels(guild):
    member = guild.me
    if member is None:
        return
    for channel in guild.voice_channels:
        permissions = channel.permissions_for(member)
        if not (permissions.view_channel and permissions.connect):
            continue
        members = channel.members
        if channel.user_limit and len(members) >= channel.user_limit:
            if not permissions.move_members and member not in members:
                continue
        yield channel


def _channel_statuses(guild, channel):
    statuses = []
    if (
        isinstance(channel, discord.StageChannel)
        or getattr(channel, "type", None) == discord.ChannelType.stage_voice
    ):
        statuses.append("stage")
    member = guild.me
    if member is None:
        return statuses
    permissions = channel.permissions_for(member)
    if not (permissions.view_channel and permissions.connect):
        statuses.append("no access")
    else:
        members = channel.members
        if channel.user_limit and len(members) >= channel.user_limit:
            if not permissions.move_members and member not in members:
                statuses.append("full")
    return statuses


def explorer_voice_channels(guild):
    """List cached voice and stage channels with non-joinable reasons."""
    stage_channels = getattr(guild, "stage_channels", ())
    try:
        stage_channels = list(stage_channels)
    except TypeError:
        stage_channels = []
    for channel in [*guild.voice_channels, *stage_channels]:
        statuses = _channel_statuses(guild, channel)
        yield channel, ", ".join(statuses) or None


def favorite_name(alias):
    alias = alias.casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", alias):
        raise ValueError("Use a favorite name of 1–32 letters, digits, underscores or hyphens.")
    return alias


def _favorite_path(account_id):
    return config.settings.recordings_dir / f".voice-favorites-{account_id}.json"


# Completion asks for favorites on every keystroke. Reuse the parsed file until
# its mtime changes, and key the cache by path so separate accounts and
# recordings directories cannot share stale entries.
_favorites_cache = {}


def read_favorites(account_id):
    path = _favorite_path(account_id)
    try:
        modified = path.stat().st_mtime_ns
    except FileNotFoundError:
        _favorites_cache.pop(path, None)
        return {}
    except OSError as error:
        raise ValueError("Couldn't read your saved voice favorites.") from error
    cached = _favorites_cache.get(path)
    if cached is not None and cached[0] == modified:
        return dict(cached[1])
    try:
        favorites = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(favorites, dict) or any(
            favorite_name(alias) != alias or not isinstance(destination, list)
            or len(destination) != 2 or any(type(value) is not int or value <= 0 for value in destination)
            for alias, destination in favorites.items()
        ):
            raise ValueError("invalid favorites")
    except FileNotFoundError:
        _favorites_cache.pop(path, None)
        return {}
    except (OSError, ValueError) as error:
        _favorites_cache.pop(path, None)
        raise ValueError("Couldn't read your saved voice favorites.") from error
    _favorites_cache[path] = (modified, dict(favorites))
    return favorites


def write_favorites(account_id, favorites):
    path = _favorite_path(account_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, json.dumps(favorites, sort_keys=True))
    except OSError as error:
        raise ValueError("Couldn't save your voice favorites.") from error
    _favorites_cache.pop(path, None)
