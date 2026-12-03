"""Discord voice destination access and persistent bookmarks."""

import json
import os
import re
from tempfile import NamedTemporaryFile

from . import config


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
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = file.name
            json.dump(favorites, file, sort_keys=True)
        os.replace(temporary, path)
        temporary = None
        _favorites_cache.pop(path, None)
    except OSError as error:
        raise ValueError("Couldn't save your voice favorites.") from error
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
