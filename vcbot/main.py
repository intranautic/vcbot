"""Command handlers, voice playback and the Discord client itself.

This module is imported by :mod:`vcbot.cli` after command-line parsing has
already succeeded, so the imports below may pull in the voice and ML stack
without slowing down ``--help`` or an argument error.
"""

import asyncio
import io
import logging
import math
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from functools import partial
from weakref import WeakKeyDictionary, WeakValueDictionary

import discord
import yt_dlp
from discord.ext import commands

from . import config
from .archive import AUDIO_ONLY_MARKER, find_session, list_sessions, parse_listing
from .destinations import favorite_name, joinable_voice_channels, read_favorites, write_favorites
from .exports import (
    EXPORT_FORMATS,
    RETRANSCRIPTIONS,
    export_text,
    format_timestamp,
    iter_markers,
    parse_retranscribe,
    retranscribe_session,
    validate_retranscription,
)
from .files import atomic_write_text
from .speech import (
    VOICE_PATTERN,
    available_voices,
    is_url_target,
    load_audio_file,
    load_audio_stream,
    synthesize_speech,
)
from .terminal import TerminalContext
from .transcription import (
    LEVEL_WINDOW,
    PCM_BYTES_PER_SECOND,
    RecordingUnavailable,
    TranscribingVoiceClient,
    get_stream_pool,
    input_level,
    prepare_model,
    recording_models,
    session_status,
    transcript_tail,
    wait_for_recordings,
)
from .whisper_backend import (
    _SKIP_WHISPER_GENERATION_WARNING,
    WhisperBackendError,
    _SkipWhisperChunkLog,
    gpu_status,
)

logger = logging.getLogger(__name__)


COMMAND_PREFIX = config.settings.prefix


def command_prefix(client, message):
    if message.author.id == client.user.id and message.content.startswith(COMMAND_PREFIX):
        return COMMAND_PREFIX
    # Only expose exact public command names after a mention of this account.
    mention = re.match(
        rf"<@!?{client.user.id}>\s*{re.escape(COMMAND_PREFIX)}(?=(?:tts|log|rolling)(?:\s|$))",
        message.content,
    )
    return mention.group() if mention else []


class EphemeralContext(commands.Context):
    async def send(self, content=None, **kwargs):
        kwargs.setdefault("delete_after", config.settings.reply_delete_after)
        # Command output may echo user-provided labels; never resolve mentions.
        kwargs.setdefault("allowed_mentions", discord.AllowedMentions.none())
        return await super().send(content, **kwargs)


class EphemeralHelpCommand(commands.DefaultHelpCommand):
    def get_destination(self):
        return self.context

    async def filter_commands(self, commands, /, **kwargs):
        if isinstance(self.context, TerminalContext):
            commands = [command for command in commands if not command.extras.get("discord_only")]
        return await super().filter_commands(commands, **kwargs)

    async def send_command_help(self, command):
        if isinstance(self.context, TerminalContext) and command.extras.get("discord_only"):
            await self.get_destination().send("Unknown command. Type help to list commands.")
            return
        await super().send_command_help(command)


class SelfBot(commands.Bot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_tasks = set()
        self.model_lifecycle_started = False
        self.rolling_tasks = {}

    async def get_context(self, message, /, *, cls=EphemeralContext):
        return await super().get_context(message, cls=cls)

    def start_model_lifecycle(self):
        """Start optional model preload and idle eviction exactly once."""
        if self.model_lifecycle_started:
            return
        self.model_lifecycle_started = True
        if config.settings.preload_model:
            self._spawn_model_task(_preload_configured_model())
        if config.settings.whisper_idle_seconds is not None:
            self._spawn_model_task(_evict_idle_models())

    def _spawn_model_task(self, coroutine):
        task = asyncio.create_task(coroutine)
        self.model_tasks.add(task)
        task.add_done_callback(self.model_tasks.discard)

    async def close(self):
        try:
            tasks = self.model_tasks | set(self.rolling_tasks.values())
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await super().close()
        finally:
            await wait_for_recordings()


async def _preload_configured_model():
    name = config.settings.whisper_model
    try:
        device = await asyncio.to_thread(prepare_model, name)
    except Exception:
        logger.exception("Could not preload Whisper model %s", name)
        return
    logger.info("Preloaded Whisper model %s on %s", name, device)


async def _evict_idle_models():
    idle = config.settings.whisper_idle_seconds
    if idle is None:
        return
    pool = get_stream_pool()
    interval = min(30.0, max(1.0, idle / 2))
    while True:
        await asyncio.sleep(interval)
        dropped = await asyncio.to_thread(pool.evict_idle, idle)
        if dropped:
            logger.info("Evicted %d idle Whisper model(s)", dropped)


bot = SelfBot(
    command_prefix=command_prefix,
    help_command=EphemeralHelpCommand(),
    user_bot=True,
)
preparing_playback = set()
playback_labels = WeakKeyDictionary()
playback_queues = WeakKeyDictionary()
preparing_recording = {}
last_recorded_channel = {}
last_terminal_recording = None
remote_voice_clients = WeakValueDictionary()
vad_default = config.settings.whisper_vad
# One lifecycle lock per voice connection. A stalled Discord connect in one
# guild must not block pause/skip/leave on another guild or a private call.
# Weak values let connections and test event loops disappear without retaining
# a lock for every guild ever seen.
_voice_locks = WeakValueDictionary()


def voice_lifecycle_lock(*, voice=None, guild=None, channel=None):
    """Return the lifecycle lock for the connection a command will touch."""
    if voice is not None:
        target_guild = getattr(voice, "guild", None)
    elif channel is not None:
        target_guild = getattr(channel, "guild", None)
    else:
        target_guild = guild
    key = ("guild", target_guild.id) if target_guild is not None else ("private",)
    loop = asyncio.get_running_loop()
    cache_key = (key, id(loop))
    lock = _voice_locks.get(cache_key)
    if lock is None:
        lock = asyncio.Lock()
        _voice_locks[cache_key] = lock
    return lock


@dataclass(slots=True)
class PlaybackQueue:
    channel_id: int
    pending: list[str] = field(default_factory=list)
    task: asyncio.Task | None = None
    loading: str | None = None


def remote_voice_in_context(ctx):
    # Public commands can only use a connection local to the conversation.
    if isinstance(ctx, TerminalContext) or ctx.author.id != ctx.bot.user.id:
        return None
    voice = remote_voice_clients.get(ctx.channel.id)
    if voice is not None and voice.guild is not None and voice.guild.voice_client is voice:
        return voice
    remote_voice_clients.pop(ctx.channel.id, None)
    return None


def conversation_voice(ctx):
    remote_voice = remote_voice_in_context(ctx)
    if remote_voice is not None:
        return remote_voice
    if ctx.guild:
        return ctx.voice_client
    # discord.py-self uses one account-wide voice client for all private calls.
    voice = ctx.bot.voice_client
    if voice and getattr(voice.channel, "id", None) == ctx.channel.id:
        return voice
    return None


def voice_in_context(ctx):
    voice = conversation_voice(ctx)
    if voice is not None or ctx.author.id != ctx.bot.user.id:
        return voice
    # The console and Discord commands share the client's live connections.
    # Without a conversation route, only select a destination if it is unambiguous.
    connected = [client for client in ctx.bot.voice_clients if client.is_connected()]
    return connected[0] if len(connected) == 1 else None


def join_hint(ctx):
    if ctx.channel.id == 0:
        return f"No active voice connection here. Use `{COMMAND_PREFIX}join <server voice channel link>` or `:use`."
    usage = "join [name, mention, or channel ID]" if ctx.guild else "join"
    return f"No active voice connection here. Use `{COMMAND_PREFIX}{usage}` to connect."


def voice_destination(ctx, channel):
    if getattr(channel, "guild", None) is not None:
        return channel.mention if channel.guild == ctx.guild else f"<{channel.jump_url}>"
    call = "group DM call" if isinstance(channel, discord.GroupChannel) else "DM call"
    return f"{'this' if channel.id == ctx.channel.id else 'a'} {call}"


def latency_text(seconds):
    return f"{seconds * 1000:.0f} ms" if math.isfinite(seconds) else "unavailable"


def _discard_prepared_audio(task):
    try:
        source = task.result()
    except (Exception, asyncio.CancelledError):
        return
    source.cleanup()


def _self_audio_settings(settings, user_id):
    for context in settings.user_audio_settings:
        if str(context.user_id) == str(user_id):
            return context.volume, context.muted
    return None, None


async def _restore_self_volume(ctx):
    """Raise the account's own per-user volume to 100% and unmute it.

    Discord remembers per-user audio context settings across sessions, so a
    slider left at 0 or a muted user would stay silent during playback.
    """
    settings = ctx.bot.settings
    if settings is None:
        return
    user_id = ctx.bot.user.id
    volume, muted = _self_audio_settings(settings, user_id)
    if volume is not None and volume >= 99.9 and not muted:
        return
    # UserSettings.edit() cannot serialize AudioContext objects, so edit the
    # proto payload directly and PATCH it back.
    payload = settings.to_dict()
    users = payload.setdefault("audio_context_settings", {}).setdefault("user", {})
    entry = dict(users.get(str(user_id)) or {})
    entry["volume"] = 100.0
    entry["muted"] = False
    entry["modified_at"] = str(int(time.time() * 1000))
    users[str(user_id)] = entry
    await ctx.bot.http.edit_proto_settings(1, settings.dict_to_base64(payload))


def _self_voice_state(ctx, voice):
    channel = getattr(voice, "channel", None)
    guild = getattr(channel, "guild", None)
    if guild is None:
        # discord.py-self keeps private call voice states on the client state.
        return getattr(ctx.bot.user, "voice", None)
    member = guild.get_member(ctx.bot.user.id)
    return getattr(member, "voice", None)


async def _restore_self_mute(ctx, voice):
    """Clear the account's self-mute and self-deafen flags for this call.

    Discord persists both flags on the account, so joining while muted would
    keep the microphone-side playback path silent.
    """
    state = _self_voice_state(ctx, voice)
    if state is not None and not state.self_mute and not state.self_deaf:
        return
    channel = voice.channel
    if channel is None:
        return
    guild = getattr(channel, "guild", None)
    target = guild if guild is not None else ctx.bot
    await target.change_voice_state(channel=channel, self_mute=False, self_deaf=False)


async def prepare_playback(ctx, voice):
    """Make the account able to hear playback before audio starts."""
    try:
        await _restore_self_volume(ctx)
    except Exception:
        logger.debug("Could not raise the account's own volume", exc_info=True)
    try:
        await _restore_self_mute(ctx, voice)
    except Exception:
        logger.debug("Could not clear the account's self-mute state", exc_info=True)


async def start_playback(
    ctx, load_source, *, signal_type, busy_message, missing_message=None, label=None, queued_voice=None,
):
    """Reserve one playback slot while the source is prepared off the event loop."""
    candidate = queued_voice[0] if queued_voice else voice_in_context(ctx)
    lock = voice_lifecycle_lock(voice=candidate, guild=ctx.guild)
    async with lock:
        voice, queue = queued_voice if queued_voice else (voice_in_context(ctx), None)
        if not voice or not voice.is_connected() or (
            queue is not None and (
                playback_queues.get(voice) is not queue or voice.channel.id != queue.channel_id
            )
        ):
            raise ValueError(missing_message or join_hint(ctx))
        if voice in preparing_playback or voice in playback_labels or voice.is_playing() or voice.is_paused():
            raise ValueError(busy_message)
        channel_id = voice.channel.id
        preparing_playback.add(voice)

    source = None
    loop = asyncio.get_running_loop()
    try:
        preparation = asyncio.create_task(asyncio.to_thread(load_source))
        try:
            source = await asyncio.shield(preparation)
        except asyncio.CancelledError:
            preparation.add_done_callback(_discard_prepared_audio)
            raise
        async with lock:
            if (not voice.is_connected() or voice.channel.id != channel_id
                    or (queue is None and voice_in_context(ctx) is not voice)):
                raise ValueError("The voice connection changed. Join voice here and retry.")
            marker = object()

            def after_playback(error):
                if error is not None:
                    logger.error("Playback failed (channel=%s)", channel_id, exc_info=error)
                else:
                    logger.debug("Playback ended (channel=%s)", channel_id)
                try:
                    loop.call_soon_threadsafe(_playback_finished, ctx, voice, marker)
                except RuntimeError:
                    if not loop.is_closed():
                        raise

            await prepare_playback(ctx, voice)
            if not voice.is_connected() or voice.channel.id != channel_id:
                raise ValueError("The voice connection changed. Join voice here and retry.")
            voice.play(source, signal_type=signal_type, after=after_playback)
            playback_labels[voice] = (marker, getattr(source, "title", None) or label or "TTS")
            logger.debug("Playback started (channel=%s)", channel_id)
            playing_source, source = source, None
            return playing_source
    finally:
        preparing_playback.discard(voice)
        if source is not None:
            source.cleanup()
        _start_queue(ctx, voice)


def _playback_finished(ctx, voice, marker):
    if playback_labels.get(voice, (None,))[0] is marker:
        playback_labels.pop(voice, None)
    _start_queue(ctx, voice)


def _start_queue(ctx, voice):
    queue = playback_queues.get(voice)
    if queue is None:
        return
    if not voice.is_connected() or voice.channel.id != queue.channel_id:
        _discard_queue(voice)
        return
    if queue.pending and queue.task is None and voice not in preparing_playback and voice not in playback_labels:
        if not (voice.is_playing() or voice.is_paused()):
            queue.task = asyncio.create_task(_play_next(ctx, voice, queue))


def _discard_queue(voice):
    queue = playback_queues.pop(voice, None)
    playback_labels.pop(voice, None)
    if queue is not None and queue.task is not None and queue.task is not asyncio.current_task():
        queue.task.cancel()


async def _play_next(ctx, voice, queue):
    try:
        while queue.pending and voice.is_connected() and voice.channel.id == queue.channel_id:
            if voice in preparing_playback or voice in playback_labels or voice.is_playing() or voice.is_paused():
                return
            queue.loading = queue.pending.pop(0)
            try:
                await _play_target(ctx, queue.loading, queued_voice=(voice, queue))
            except Exception:
                logger.warning("Could not play queued audio (channel=%s)", queue.channel_id, exc_info=True)
                try:
                    await ctx.send("Couldn't play a queued item. Moving on to the next item.")
                except (discord.HTTPException, OSError):
                    logger.debug("Couldn't report playback error", exc_info=True)
                continue
            return
    finally:
        queue.loading = None
        queue.task = None
        if not asyncio.current_task().cancelling() and playback_queues.get(voice) is queue:
            _start_queue(ctx, voice)


@bot.event
async def on_ready():
    logger.info("Discord gateway ready")
    bot.start_model_lifecycle()


@bot.event
async def on_resumed():
    logger.info("Discord gateway session resumed")


@bot.event
async def on_disconnect():
    logger.info("Discord gateway disconnected")


@bot.event
async def on_command(ctx):
    logger.debug("Command started: %s (chat=%s)", ctx.command, ctx.channel.id)


@bot.event
async def on_command_completion(ctx):
    logger.debug("Command completed: %s (chat=%s)", ctx.command, ctx.channel.id)


@bot.command()
async def ping(ctx: commands.Context):
    """Show the Discord gateway latency."""
    await ctx.send(f"Pong! {latency_text(ctx.bot.latency)}")


VOICE_CHANNEL_LINK = re.compile(
    r"https?://(?:(?:www|canary|ptb)\.)?discord(?:app)?\.com/channels/"
    r"([0-9]{1,20})/([0-9]{1,20})/?(?:[?#]\S*)?",
    re.IGNORECASE,
)


def remote_voice_channel(ctx, server_id, channel_id):
    guild = ctx.bot.get_guild(int(server_id))
    if guild is None:
        raise ValueError("The specified server is not available to this account.")

    channel = guild.get_channel(int(channel_id))
    if not isinstance(channel, discord.VoiceChannel):
        raise ValueError("The specified channel is not a voice channel in that server.")
    return channel


def guild_voice_channel(ctx, target):
    if not target:
        if isinstance(ctx.channel, discord.VoiceChannel):
            return ctx.channel
        voice_state = getattr(ctx.author, "voice", None)
        if voice_state and isinstance(voice_state.channel, discord.VoiceChannel):
            return voice_state.channel
        raise ValueError(
            f"Use `{COMMAND_PREFIX}join <name, mention, or channel ID>`, "
            f"or send `{COMMAND_PREFIX}join` from a voice channel's chat."
        )

    channel_id = re.fullmatch(r"(?:<#([0-9]{1,20})>|([0-9]{1,20}))", target)
    if channel_id:
        channel = ctx.guild.get_channel(int(channel_id[1] or channel_id[2]))
        if isinstance(channel, discord.VoiceChannel):
            return channel
        raise ValueError("That ID does not belong to a voice channel in this server.")

    name = target.casefold()
    matches = [channel for channel in ctx.guild.voice_channels if channel.name.casefold() == name]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError("Multiple voice channels have that name. Use a channel mention or ID.")
    raise ValueError("No voice channel with that name was found in this server.")


@bot.command(usage="[voice channel or link | server_id channel_id | @favorite]")
async def join(ctx: commands.Context, *, target: str = ""):
    """Join this private call or a server voice channel by link, name, mention, or IDs."""
    target = target.strip()
    if target.startswith("@"):
        try:
            alias = favorite_name(target[1:])
            destination = read_favorites(ctx.bot.user.id).get(alias)
            if destination is None:
                raise ValueError(f"No voice favorite named `{alias}`.")
            target = " ".join(map(str, destination))
        except ValueError as error:
            await ctx.send(str(error))
            return
    link = target[1:-1] if target.startswith("<") and target.endswith(">") else target
    is_link = link.lower().startswith(("https://", "http://"))
    ids = VOICE_CHANNEL_LINK.fullmatch(link) if is_link else re.fullmatch(
        r"([0-9]{1,20})\s+([0-9]{1,20})", target
    )
    if is_link and not ids:
        await ctx.send("Paste a Discord channel link like `https://discord.com/channels/<server_id>/<channel_id>`.")
        return
    if ids or ctx.guild:
        try:
            channel = remote_voice_channel(ctx, *ids.groups()) if ids else guild_voice_channel(ctx, target)
        except ValueError as error:
            await ctx.send(str(error))
            return
        guild = channel.guild
        options = {}
    else:
        channel = ctx.channel
        if not isinstance(channel, (discord.DMChannel, discord.GroupChannel)):
            if channel.id == 0:
                await ctx.send(join_hint(ctx))
            else:
                await ctx.send(f"Use `{COMMAND_PREFIX}join` in a direct message or group DM.")
            return
        if target and (not re.fullmatch(r"[0-9]{1,20}", target) or int(target) != channel.id):
            await ctx.send(f"Send `{COMMAND_PREFIX}join` in the conversation whose call you want to join.")
            return
        guild = None
        options = {"ring": False}

    lock = voice_lifecycle_lock(channel=channel)
    async with lock:
        voice = guild.voice_client if guild else ctx.bot.voice_client
        if voice and (getattr(voice.channel, "id", None) != channel.id or not voice.is_connected()):
            _discard_queue(voice)
            await voice.disconnect(force=True)
            voice = None
        if voice is None:
            voice = await channel.connect(
                cls=TranscribingVoiceClient, timeout=config.settings.voice_timeout, **options,
            )
        if isinstance(ctx, TerminalContext):
            ctx.joined_channel = channel
        elif guild is not None and guild != ctx.guild:
            remote_voice_clients[ctx.channel.id] = voice
        else:
            remote_voice_clients.pop(ctx.channel.id, None)
        logger.debug("Voice joined (chat=%s, target=%s)", ctx.channel.id, channel.id)

    record_hint = f"Use `{COMMAND_PREFIX}record`"
    if guild is not None and guild != ctx.guild:
        record_hint += " here or in the destination server"
    await ctx.send(f"Connected to {voice_destination(ctx, channel)}. {record_hint} to begin recording.")


async def _send_lines(ctx, heading, lines):
    pages = commands.Paginator(prefix=None, suffix=None, max_size=1000)
    pages.add_line(heading)
    for line in lines:
        pages.add_line(line)
    for page in pages.pages:
        await ctx.send(page, allowed_mentions=discord.AllowedMentions.none())


def _discovery_guild(ctx, server):
    if not server and ctx.guild is not None:
        return ctx.guild
    if re.fullmatch(r"[0-9]{1,20}", server):
        guild = ctx.bot.get_guild(int(server))
        if guild is not None:
            return guild
    elif server:
        matches = [guild for guild in ctx.bot.guilds if guild.name.casefold() == server.casefold()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Multiple servers have that name. Use the server ID from `{COMMAND_PREFIX}list servers`.")
    raise ValueError(
        f"Use `{COMMAND_PREFIX}discover [--sort] <server name or ID>`. "
        f"Find IDs with `{COMMAND_PREFIX}list servers`."
    )


@bot.command(usage="[--sort] [server name or ID]")
async def discover(ctx: commands.Context, *, server: str = ""):
    """List joinable voice channels; use --sort to show the most populated first."""
    server, sort_by_count = re.subn(r"^--sort(?:\s+|$)|\s+--sort$", "", server.strip())
    try:
        guild = _discovery_guild(ctx, server)
    except ValueError as error:
        await ctx.send(str(error))
        return
    if guild.me is None:
        await ctx.send("Couldn't determine your permissions in that server.")
        return
    channels = [(channel, len(channel.members)) for channel in joinable_voice_channels(guild)]
    if sort_by_count:
        channels.sort(key=lambda entry: entry[1], reverse=True)
    lines = []
    for channel, count in channels:
        limit = channel.user_limit
        name = discord.utils.escape_markdown(channel.name)
        occupancy = f"{count}/{limit}" if limit else str(count)
        lines.append(f"- {name} · {occupancy} connected · `{COMMAND_PREFIX}join {guild.id} {channel.id}`")
    name = discord.utils.escape_markdown(guild.name)
    await _send_lines(ctx, f"**Voice channels in {name}**", lines or ["No joinable voice channels found."])


@bot.command(usage="[add <alias> | remove <alias>]")
async def favorite(ctx: commands.Context, *, args: str = ""):
    """List or manage saved server voice channels."""
    try:
        favorites = read_favorites(ctx.bot.user.id)
        if not args.strip():
            lines = []
            for alias, (server_id, channel_id) in sorted(favorites.items()):
                try:
                    channel = remote_voice_channel(ctx, server_id, channel_id)
                except ValueError:
                    location = f"unavailable ({server_id}/{channel_id})"
                else:
                    location = discord.utils.escape_markdown(f"{channel.guild.name} / {channel.name}")
                lines.append(f"- `{COMMAND_PREFIX}join @{alias}` · {location}")
            await _send_lines(ctx, "**Voice favorites**", lines or ["No voice favorites yet."])
            return
        words = args.split()
        if len(words) != 2 or words[0].lower() not in ("add", "remove"):
            raise ValueError(f"Usage: `{COMMAND_PREFIX}favorite [add <alias> | remove <alias>]`.")
        action, alias = words[0].lower(), favorite_name(words[1])
        if action == "add":
            voice = voice_in_context(ctx)
            if not voice or not voice.is_connected() or not isinstance(voice.channel, discord.VoiceChannel):
                raise ValueError("Connect to a server voice channel before saving a favorite.")
            if alias in favorites:
                raise ValueError(f"`{alias}` already exists. Remove it before reusing the name.")
            favorites[alias] = [voice.channel.guild.id, voice.channel.id]
            reply = f"Saved `{alias}`. Use `{COMMAND_PREFIX}join @{alias}` to return."
        else:
            if alias not in favorites:
                raise ValueError(f"No voice favorite named `{alias}`.")
            del favorites[alias]
            reply = f"Removed `{alias}`."
        write_favorites(ctx.bot.user.id, favorites)
    except ValueError as error:
        reply = str(error)
    await ctx.send(reply)


@bot.command()
async def vc_active(ctx: commands.Context):
    """Show the voice connection this conversation controls."""
    voice = voice_in_context(ctx)
    if voice is None:
        lines = [join_hint(ctx)]
        state = getattr(ctx.author, "voice", None)
        if state and state.channel is not None:
            lines.append(
                f"Discord shows you in {voice_destination(ctx, state.channel)}, "
                "but the selfbot has no audio connection here."
            )
        elif any(client.is_connected() for client in ctx.bot.voice_clients):
            lines.append(
                "Voice is connected elsewhere. Run this command in the destination server "
                "or the conversation that joined it."
            )
    else:
        channel = voice.channel
        destination = voice_destination(ctx, channel) if channel is not None else "channel unavailable"
        connection = "Connected" if voice.is_connected() else "Not connected (client still registered)"
        if conversation_voice(ctx) is not voice:
            route = "Shared connection"
        else:
            route = "Remote join" if voice.guild is not None and voice.guild != ctx.guild else "Local"
        playback = "Idle"
        if voice in preparing_playback:
            playback = "Preparing"
        elif voice.is_paused():
            playback = "Paused"
        elif voice.is_playing():
            playback = "Playing"
        recording = "Off"
        if voice.recording is not None and voice.recording.audio_only:
            recording = "Active (audio only)"
        elif voice.recording is not None:
            recording = (
                f"Active (`{voice.recording.model_name}`, lang `{voice.recording.language}`, "
                f"VAD {'on' if voice.recording.vad else 'off'} "
                f"on `{voice.recording.streams.device}`)"
            )
        elif voice.finishing is not None and not voice.finishing.done():
            recording = "Finishing"
        lines = [
            "**Active voice session**",
            f"**Destination:** {destination}",
            f"**Voice:** {connection} · {route}",
            f"**Playback:** {playback} · **Recording:** {recording}",
        ]
    await ctx.send("\n".join(lines), allowed_mentions=discord.AllowedMentions.none())


@bot.command()
async def diagnostics(ctx: commands.Context):
    """Show gateway, voice, and local dependency health without starting playback or recording."""
    voice = voice_in_context(ctx)
    clients = ctx.bot.voice_clients
    connected = sum(client.is_connected() for client in clients)
    status = "Ready" if ctx.bot.is_ready() else "Not ready"
    ffmpeg = "available" if shutil.which("ffmpeg") else "missing from PATH"
    espeak = "available" if shutil.which("espeak-ng") or shutil.which("espeak") else "missing from PATH"
    opus = "loaded" if discord.opus.is_loaded() else "not loaded yet"
    lines = [
        "**Selfbot diagnostics**",
        f"**Runtime:** Python {sys.version.split()[0]} · discord.py-self {discord.__version__}",
        f"**Gateway:** {status} · {latency_text(ctx.bot.latency)}",
        f"**Voice clients:** {connected} connected / {len(clients)} registered",
        f"**Local tools:** FFmpeg {ffmpeg} · eSpeak {espeak} · Opus {opus}",
        f"**Transcription workers:** up to {config.worker_count()}",
    ]
    if voice is None:
        lines.append("**This chat:** no voice client routed here")
    else:
        channel_id = getattr(voice.channel, "id", None)
        connection = "connected" if voice.is_connected() else "not connected"
        lines.append(f"**This chat:** {connection} · channel ID `{channel_id or 'unavailable'}`")
        lines.append(f"**Voice latency:** {latency_text(voice.latency)}")
        if voice.recording is not None:
            lines.extend(voice.recording.diagnostics())
    await ctx.send("\n".join(lines))


@bot.command()
async def gpu(ctx: commands.Context):
    """Check local Whisper GPU acceleration without loading a model."""
    status = await asyncio.to_thread(gpu_status)
    await ctx.send(status, allowed_mentions=discord.AllowedMentions.none())


@bot.command(name="list", usage="dms|servers")
async def list_destinations(ctx: commands.Context, *, category: str = ""):
    """List direct messages or servers and their IDs."""
    category = category.strip().casefold()
    if category == "dms":
        try:
            destinations = await ctx.bot.fetch_private_channels()
        except discord.HTTPException:
            await ctx.send("Discord could not load your DMs. Try again later.")
            return
        heading = "DMs and group DMs"
    elif category == "servers":
        destinations = ctx.bot.guilds
        heading = "Servers"
    else:
        await ctx.send(f"Usage: `{COMMAND_PREFIX}list dms` or `{COMMAND_PREFIX}list servers`.")
        return

    if not destinations:
        await ctx.send(f"No {heading.lower()} found.")
        return

    # Discord counts UTF-16 units; 1,000 Python characters always fit.
    pages = commands.Paginator(prefix=None, suffix=None, max_size=1000)
    pages.add_line(f"**{heading} ({len(destinations)})**")
    for name, destination_id in sorted(
        ((str(destination), destination.id) for destination in destinations),
        key=lambda entry: (entry[0].casefold(), entry[1]),
    ):
        name = discord.utils.escape_markdown(" ".join(name.split()))
        pages.add_line(f"- {name} — `{destination_id}`")
    for page in pages.pages:
        await ctx.send(page, allowed_mentions=discord.AllowedMentions.none())


@bot.command()
async def vc_list(ctx: commands.Context):
    """List connected users and their mute and deafen status."""
    channel = ctx.channel
    call = getattr(channel, "call", None) if not ctx.guild else None
    remote_voice = remote_voice_in_context(ctx)
    if remote_voice is not None and remote_voice.is_connected():
        channel, call = remote_voice.channel, None
    elif call is None and not isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
        voice = voice_in_context(ctx)
        state = getattr(ctx.author, "voice", None)
        channel = voice.channel if voice and voice.is_connected() else getattr(state, "channel", None)

    if isinstance(channel, (discord.VoiceChannel, discord.StageChannel)):
        states = channel.voice_states
        members = {user_id: channel.guild.get_member(user_id) for user_id in states}
        heading = discord.utils.escape_markdown(channel.name)
    elif call is not None:
        states = call.voice_states
        members = {member.id: member for member in call.members}
        heading = "This call"
    else:
        await ctx.send(join_hint(ctx))
        return

    if not states:
        await ctx.send("Nobody is connected to this voice channel or call.")
        return

    roster = []
    for user_id, state in states.items():
        member = members.get(user_id) or ctx.bot.get_user(user_id)
        name = member.display_name if member else f"User {user_id}"
        if state.mute or state.self_mute:
            microphone = "Muted"
        elif state.suppress:
            microphone = "Mic suppressed"
        else:
            microphone = "Unmuted"
        hearing = "Deafened" if state.deaf or state.self_deaf else "Not deafened"
        roster.append((name, microphone, hearing))

    pages = commands.Paginator(prefix=None, suffix=None)
    pages.add_line(f"**{heading} — {len(roster)} connected**")
    for name, microphone, hearing in sorted(roster, key=lambda entry: entry[0].casefold()):
        pages.add_line(f"- {discord.utils.escape_markdown(name)} — {microphone} · {hearing}")
    for page in pages.pages:
        await ctx.send(page, allowed_mentions=discord.AllowedMentions.none())


TTS_USAGE = (
    f"Usage: `{COMMAND_PREFIX}tts [--voice <name>] [--speed <80-450>] [--pitch <0-99>] "
    f"[--amplitude <0-200>] <text>`. Example: `{COMMAND_PREFIX}tts --voice fr Bonjour`."
)


def _parse_tts_options(raw: str):
    speech_voice = config.settings.tts_voice
    speed = config.settings.tts_speed
    pitch = config.settings.tts_pitch
    amplitude = config.settings.tts_amplitude
    remaining = raw.strip()

    while remaining:
        parts = remaining.split(maxsplit=2)
        flag = parts[0]
        if flag not in ("-v", "--voice", "-s", "--speed", "-p", "--pitch", "-a", "--amplitude"):
            break
        if len(parts) < 3:
            return None, TTS_USAGE
        value, remaining = parts[1], parts[2]
        if flag in ("-v", "--voice"):
            if not VOICE_PATTERN.fullmatch(value):
                return None, "Use an eSpeak voice name like `fr`, `en-us`, or `en-us+whisper`."
            speech_voice = value
        elif flag in ("-s", "--speed"):
            if not value.isdecimal() or not (80 <= int(value) <= 450):
                return None, "Use a speaking speed between `80` and `450` words per minute."
            speed = int(value)
        elif flag in ("-p", "--pitch"):
            if not value.isdecimal() or not (0 <= int(value) <= 99):
                return None, "Use a pitch value between `0` and `99`."
            pitch = int(value)
        elif flag in ("-a", "--amplitude"):
            if not value.isdecimal() or not (0 <= int(value) <= 200):
                return None, "Use an amplitude (volume) value between `0` and `200`."
            amplitude = int(value)

    if not remaining:
        return None, TTS_USAGE
    return (remaining, speech_voice, speed, pitch, amplitude), None


@bot.command()
async def tts(ctx: commands.Context, *, text: str = ""):
    """Speak in voice. Others can invoke this command by mentioning the account first."""
    parsed, error_message = _parse_tts_options(text)
    if error_message:
        await ctx.send(error_message)
        return
    utterance, speech_voice, speed, pitch, amplitude = parsed

    try:
        await start_playback(
            ctx,
            partial(synthesize_speech, utterance, speech_voice, speed=speed, pitch=pitch, amplitude=amplitude),
            signal_type="voice",
            busy_message="Audio is already playing or being prepared here.",
            missing_message="I'm not connected to voice here." if ctx.author.id != ctx.bot.user.id else None,
        )
    except (FileNotFoundError, ValueError) as error:
        await ctx.send(str(error))
    except subprocess.CalledProcessError:
        await ctx.send("eSpeak couldn't synthesize that text. Check that the selected voice is installed.")


@bot.command()
async def voices(ctx: commands.Context, *, query: str = ""):
    """List installed eSpeak voices and variants, optionally filtered by a query."""
    try:
        voice_names, variants = await asyncio.to_thread(available_voices)
    except FileNotFoundError as error:
        await ctx.send(str(error))
        return
    except subprocess.CalledProcessError:
        await ctx.send("Could not query installed eSpeak voices.")
        return

    needle = query.strip().lower()
    if needle:
        voice_names = [v for v in voice_names if needle in v.lower()]
        variants = [v for v in variants if needle in v.lower()]
    if not voice_names and not variants:
        await ctx.send(f"No eSpeak voices or variants matched `{query.strip()}`.")
        return

    lines = []
    if voice_names:
        shown = ", ".join(f"`{v}`" for v in voice_names[:40])
        suffix = f" (+{len(voice_names) - 40} more)" if len(voice_names) > 40 else ""
        lines.append(f"Voices: {shown}{suffix}")
    if variants:
        shown = ", ".join(f"`+{v}`" for v in variants[:30])
        suffix = f" (+{len(variants) - 30} more)" if len(variants) > 30 else ""
        lines.append(f"Variants: {shown}{suffix}")
    lines.append(f"Combine as `<voice>+<variant>` (default: `{config.settings.tts_voice}`).")
    await ctx.send("\n".join(lines))


async def _play_target(ctx, target, *, queued_voice=None):
    is_link = is_url_target(target)
    loader = load_audio_stream if is_link else load_audio_file
    return await start_playback(
        ctx, partial(loader, target),
        signal_type="music" if is_link else "voice", label=target, queued_voice=queued_voice,
        busy_message=(
            "Audio is already playing or being prepared here. "
            f"Use `{COMMAND_PREFIX}skip` to stop active playback."
        ),
    )


@bot.command()
async def play(ctx: commands.Context, *, query: str = ""):
    """Play a YouTube or SoundCloud link, or a local audio file, in voice."""
    target = query.strip()
    if not target:
        await ctx.send(f"Usage: `{COMMAND_PREFIX}play <youtube_or_soundcloud_url_or_file_path>`.")
        return

    try:
        source = await _play_target(ctx, target)
    except (FileNotFoundError, ValueError) as error:
        await ctx.send(str(error))
        return
    except yt_dlp.utils.DownloadError:
        await ctx.send(
            "Couldn't resolve audio from that link. Make sure it's a valid public YouTube or SoundCloud URL."
        )
        return
    except (subprocess.CalledProcessError, discord.ClientException):
        await ctx.send("FFmpeg couldn't decode that audio source.")
        return

    if is_url_target(target) and getattr(source, "title", None):
        await ctx.send(f"Playing **{source.title}**.", allowed_mentions=discord.AllowedMentions.none())


def _queue_position(raw, size):
    if re.fullmatch(r"[0-9]{1,2}", raw) and 1 <= int(raw) <= size:
        return int(raw) - 1
    raise ValueError("That position isn't in the pending queue.")


def _edit_queue(pending, action, argument):
    if action == "add" and argument:
        if len(pending) >= 50:
            raise ValueError("The playback queue is full (50 pending items).")
        pending.append(argument)
        return f"Added playback item {len(pending)}."
    if action == "clear" and not argument:
        pending.clear()
        return "Cleared pending playback."
    if action == "remove" and argument:
        pending.pop(_queue_position(argument, len(pending)))
        return f"Removed playback item {argument}."
    if action == "move" and len(argument.split()) == 2:
        before, after = argument.split()
        source = _queue_position(before, len(pending))
        destination = _queue_position(after, len(pending))
        pending.insert(destination, pending.pop(source))
        return f"Moved playback item {before} to {after}."
    raise ValueError(f"Usage: `{COMMAND_PREFIX}queue [add <URL or path> | remove <n> | move <from> <to> | clear]`.")


@bot.command(usage="[add <URL or path> | remove <n> | move <from> <to> | clear]")
async def queue(ctx: commands.Context, *, args: str = ""):
    """Show or edit the active voice connection's playback queue."""
    voice = voice_in_context(ctx)
    if not voice or not voice.is_connected():
        await ctx.send(join_hint(ctx))
        return
    state = playback_queues.get(voice)
    if state is None or state.channel_id != voice.channel.id:
        if state is not None:
            _discard_queue(voice)
        state = PlaybackQueue(voice.channel.id)
        playback_queues[voice] = state
    if args.strip():
        action, *words = args.strip().split(maxsplit=1)
        try:
            reply = _edit_queue(state.pending, action.lower(), words[0] if words else "")
        except ValueError as error:
            reply = str(error)
        _start_queue(ctx, voice)
        await ctx.send(reply)
        return
    label = playback_labels.get(voice, (None, "audio"))[1]
    status = "Idle"
    if voice.is_playing() or voice.is_paused() or voice in playback_labels:
        verb = "Paused" if voice.is_paused() else "Playing"
        status = f"{verb}: {_queue_label(label)}"
    elif state.loading or voice in preparing_playback:
        status = f"Preparing: {_queue_label(state.loading or 'audio')}"
    lines = [f"{index}. {_queue_label(target)}" for index, target in enumerate(state.pending, 1)]
    await _send_lines(ctx, f"**Playback queue** · {status}", lines or ["No pending items."])


def _queue_label(target):
    return discord.utils.escape_markdown(" ".join(target.split())[:180])


@bot.command()
async def pause(ctx: commands.Context):
    """Pause the current voice playback."""
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected() or not voice.is_playing():
            await ctx.send("No audio is currently playing here.")
            return
        voice.pause()
    await ctx.send(f"Paused playback. Use `{COMMAND_PREFIX}resume` to continue.")


@bot.command()
async def resume(ctx: commands.Context):
    """Resume paused voice playback."""
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected() or not voice.is_paused():
            await ctx.send("Playback is not paused here.")
            return
        await prepare_playback(ctx, voice)
        voice.resume()
    await ctx.send("Resumed playback.")


@bot.command()
async def skip(ctx: commands.Context):
    """Stop the current voice or TTS playback without leaving the call."""
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected() or not (voice.is_playing() or voice.is_paused()):
            await ctx.send("No audio is currently playing here.")
            return
        voice.stop()
    await ctx.send("Stopped playback.")


@bot.command()
async def models(ctx: commands.Context):
    """List the model names accepted by >record."""
    names = await asyncio.to_thread(recording_models)
    if not names:
        await ctx.send("No Whisper models are available.")
        return

    pages = commands.Paginator(prefix=None, suffix=None)
    pages.add_line(f"**Whisper models ({len(names)})**")
    pages.add_line(f"Select one with `{COMMAND_PREFIX}record <model>`. Weights may download on first use.")
    for name in names:
        pages.add_line(f"- `{name}`")
    for page in pages.pages:
        await ctx.send(page)


RECORD_USAGE = (
    f"Usage: `{COMMAND_PREFIX}record [--language <code|auto>] [--vad|--no-vad] [model]`. "
    f"For WAV capture only, use `{COMMAND_PREFIX}record --audio-only` without other options. "
    f"Example: `{COMMAND_PREFIX}record --language en --vad turbo`."
)


def _parse_record_options(raw: str | None):
    model_name = None
    language = config.settings.whisper_language
    vad = vad_default
    tokens = (raw or "").strip().split()
    if tokens == ["--audio-only"]:
        return (None, None, False), None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in ("-l", "--lang", "--language"):
            if index + 1 >= len(tokens):
                return None, RECORD_USAGE
            try:
                language = config.normalize_whisper_language(tokens[index + 1])
            except ValueError as error:
                return None, str(error)
            index += 2
        elif token.startswith(("--lang=", "--language=")):
            _, value = token.split("=", 1)
            if not value:
                return None, RECORD_USAGE
            try:
                language = config.normalize_whisper_language(value)
            except ValueError as error:
                return None, str(error)
            index += 1
        elif token == "--vad":
            vad = True
            index += 1
        elif token == "--no-vad":
            vad = False
            index += 1
        elif token.startswith("-"):
            return None, RECORD_USAGE
        elif model_name is None:
            model_name = token.lower()
            index += 1
        else:
            return None, RECORD_USAGE
    return (model_name or config.settings.whisper_model, language, vad), None


@bot.command()
async def stats(ctx: commands.Context):
    """Show live recording lag, skipped audio and write health."""
    voice = voice_in_context(ctx)
    if not voice or not voice.recording:
        await ctx.send("No active recording here.")
        return
    lines = voice.recording.health(voice.speakers.values(), asyncio.get_running_loop().time())
    await ctx.send("\n".join(lines), allowed_mentions=discord.AllowedMentions.none())


def _call_members(ctx, voice):
    channel = voice.channel
    if isinstance(channel, discord.DMChannel):
        return [user for user in (ctx.bot.user, channel.recipient) if user is not None]
    if isinstance(channel, discord.GroupChannel):
        return [ctx.bot.user, *channel.recipients]
    return channel.members


def _measure_levels(snapshot, vad, now):
    readings = {}
    for user_id, window in snapshot.items():
        if window.updated_at is None or now - window.updated_at > LEVEL_WINDOW:
            continue
        speech = input_level([pcm for _, pcm in window.packets], vad)[1] if window.packets else False
        readings[user_id] = (window.updated_at, window.peak, speech)
    return readings


@bot.command()
async def levels(ctx: commands.Context):
    """Show a five-second snapshot of speaker input levels during recording."""
    voice = voice_in_context(ctx)
    if not voice or not voice.recording:
        await ctx.send("No active recording here.")
        return
    recording = voice.recording
    now = asyncio.get_running_loop().time()
    snapshot = voice.level_snapshot(now)
    member_names = {member.id: member.display_name for member in _call_members(ctx, voice)}
    vad = recording.vad
    readings = await asyncio.to_thread(_measure_levels, snapshot, vad, now)
    if recording is not voice.recording:
        await ctx.send("The recording ended while measuring levels.")
        return
    lines = []
    for user_id in sorted(set(member_names) | snapshot.keys()):
        name = discord.utils.escape_markdown(member_names.get(user_id, f"User {user_id}"))
        if user_id in recording.excluded:
            detail = "excluded"
        elif user_id in readings:
            stamp, peak, speech = readings[user_id]
            db = f"{20 * math.log10(peak):.1f} dBFS" if peak else "silence"
            activity = (" · speech detected" if speech else " · no speech detected") if vad else ""
            detail = f"last packet {max(0, now - stamp):.1f}s ago · peak {db}{activity}"
        else:
            detail = "no packets in this window"
        lines.append(f"- {name} (`{user_id}`): {detail}")
    await _send_lines(ctx, f"**Speaker levels · last {LEVEL_WINDOW:g}s**", lines or ["No speakers found."])


def _recording_user(ctx, voice, target):
    numeric = re.fullmatch(r"(?:<@!?([0-9]{1,20})>|([0-9]{1,20}))", target)
    if numeric:
        return int(numeric[1] or numeric[2])
    matches = {
        member.id for member in _call_members(ctx, voice)
        if target.casefold() in (member.display_name.casefold(), member.name.casefold())
    }
    if len(matches) == 1:
        return matches.pop()
    raise ValueError("Use a user mention or ID, or an unambiguous name in the call.")


async def _record_exclusion(ctx, action, target):
    voice = voice_in_context(ctx)
    if not voice or not voice.recording:
        await ctx.send("No active recording here.")
        return
    if action == "excluded" and not target:
        lines = [f"- `{user_id}`" for user_id in sorted(voice.recording.excluded)]
        await _send_lines(ctx, "**Excluded from this recording**", lines or ["No speakers excluded."])
        return
    if not target or action == "excluded":
        await ctx.send(f"Usage: `{COMMAND_PREFIX}record exclude <user>` or `{COMMAND_PREFIX}record include <user>`.")
        return
    try:
        user_id = _recording_user(ctx, voice, target)
    except ValueError as error:
        await ctx.send(str(error))
        return
    excluded = action == "exclude"
    voice.set_recording_exclusion(user_id, excluded)
    if excluded:
        await ctx.send(f"New audio from user `{user_id}` won't be saved or transcribed in this recording.")
    else:
        await ctx.send(f"Capture and transcription enabled for user `{user_id}` in this recording.")


@bot.command(usage="[model/options | --audio-only | exclude <user> | include <user> | excluded]")
async def record(ctx: commands.Context, *, model: str = None):
    """Record audio with optional Whisper transcription."""
    global last_terminal_recording
    words = (model or "").split(maxsplit=1)
    if words and words[0].lower() in ("exclude", "include", "excluded"):
        await _record_exclusion(ctx, words[0].lower(), words[1].strip() if len(words) > 1 else "")
        return
    parsed, error_message = _parse_record_options(model)
    if error_message:
        await ctx.send(error_message)
        return
    model_name, language, vad = parsed
    if model_name is not None and model_name.endswith(".en") and language not in ("en", "auto"):
        await ctx.send(
            f"Whisper `{model_name}` is an English-only model and cannot transcribe `{language}`. "
            "Use `--language en` or a multilingual model."
        )
        return
    if model_name is not None and model_name.endswith(".en"):
        language = "en"

    voice = voice_in_context(ctx)
    lock = voice_lifecycle_lock(voice=voice, guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected():
            await ctx.send(join_hint(ctx))
            return
        if voice.recording:
            await ctx.send(f"Already recording in session `{voice.recording.directory.name}`.")
            return
        if voice in preparing_recording:
            await ctx.send("Whisper is already loading for this call.")
            return
        if voice.finishing is not None and not voice.finishing.done():
            await ctx.send("The previous recording is still being saved.")
            return
        channel_id = voice.channel.id
        preparing_recording[voice] = True
    try:
        try:
            device = None if model_name is None else await asyncio.to_thread(prepare_model, model_name)
        except (ValueError, WhisperBackendError) as error:
            if preparing_recording[voice]:
                await ctx.send(str(error))
            return
        except Exception:
            logger.exception("Could not prepare Whisper model %s", model_name)
            if preparing_recording[voice]:
                await ctx.send(f"Could not load `{model_name}`. Check the bot log for details.")
            return
        async with lock:
            if not preparing_recording[voice]:
                return
            if not voice.is_connected() or voice_in_context(ctx) is not voice or voice.channel.id != channel_id:
                await ctx.send("The voice connection changed while Whisper was loading. Join voice here and retry.")
                return
            try:
                session = voice.start_recording(model_name, language=language, vad=vad)
            except RecordingUnavailable as error:
                await ctx.send(str(error))
                return
            except Exception:
                logger.exception("Could not start recording in %s", voice.channel)
                await ctx.send(
                    "Could not start recording. Check free disk space and the recordings directory, "
                    "then look at the bot log."
                )
                return
            if conversation_voice(ctx) is voice:
                last_recorded_channel[ctx.channel.id] = voice.channel.id
            elif isinstance(ctx, TerminalContext):
                last_recorded_channel[0] = voice.channel.id
            if isinstance(ctx, TerminalContext):
                last_terminal_recording = session.directory
            destination = voice_destination(ctx, voice.channel)
            logger.debug(
                "Recording started (channel=%s, model=%s, language=%s, vad=%s, device=%s)",
                channel_id, model_name, language, vad, device,
            )
    finally:
        preparing_recording.pop(voice, None)
    if model_name is None:
        await ctx.send(
            f"Recording audio only in {destination}. Per-speaker WAVs: `{session.directory.name}`. "
            f"Use `{COMMAND_PREFIX}stop` to finish."
        )
        return
    await ctx.send(
        f"Recording audio and transcribing {destination} with Whisper `{model_name}` "
        f"(language: `{language}`, VAD: {'on' if vad else 'off'}) on `{device}` "
        f"(global Whisper limit: {session.streams.max_streams}). "
        f"Output session: `{session.directory.name}`. Use `{COMMAND_PREFIX}stop` to finish.",
    )


@bot.command(usage="<label>")
async def mark(ctx: commands.Context, *, label: str = ""):
    """Add a labelled bookmark to the active recording timeline."""
    voice = voice_in_context(ctx)
    recording = voice.recording if voice is not None else None
    if recording is None:
        await ctx.send(f"No active recording here. Start one with `{COMMAND_PREFIX}record` first.")
        return
    try:
        marker = recording.mark(label)
    except ValueError as error:
        await ctx.send(str(error))
        return
    await ctx.send(f"Marked `{marker['label']}` at **{format_timestamp(marker['time'])}** "
                   f"in `{recording.directory.name}`.")


@bot.command()
async def vad(ctx: commands.Context):
    """Toggle voice activity detection for the active recording and later ones."""
    global vad_default
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        recording = voice.recording if voice is not None else None
        if recording is not None and recording.audio_only:
            recording = None
        enabled = not (recording.vad if recording is not None else vad_default)
        vad_default = enabled
        if recording is not None:
            recording.set_vad(enabled)
    if recording is not None:
        await ctx.send(f"VAD {'on' if enabled else 'off'} for the current recording.")
    else:
        await ctx.send(f"VAD {'on' if enabled else 'off'} for the next `{COMMAND_PREFIX}record`.")


def _session_timeline_text(directory):
    marker_lines = deque(maxlen=50)
    gap_lines = deque(maxlen=50)
    gap_count = gap_total = 0
    for marker in iter_markers(directory):
        kind = str(marker.get("kind") or "marker")
        try:
            when = format_timestamp(marker["time"])
        except (KeyError, TypeError, ValueError):
            continue
        if kind == "gap":
            packets = marker.get("packets")
            if not isinstance(packets, int):
                match = re.search(r"[0-9]+", str(marker.get("label") or ""))
                packets = int(match.group()) if match else 0
            if packets:
                gap_count += 1
                gap_total += packets
                speaker = marker.get("speaker")
                gap_lines.append(
                    f"[{when}] user {speaker} · {packets} packet(s) missing"
                    if speaker is not None else f"[{when}] {packets} packet(s) missing"
                )
            continue
        label = f": {marker['label']}" if marker.get("label") else ""
        marker_lines.append(f"[{when}] {kind}{label}")
    detail = ""
    if gap_lines:
        detail += (
            f"\n\n**Gap timeline:** {gap_count} event(s) · "
            f"{gap_total} packet(s) missing\n" + "\n".join(gap_lines)
        )
    if marker_lines:
        detail += "\n\n**Timeline**\n" + "\n".join(marker_lines)
    return detail


@bot.command(usage="[list [--channel ID] [--speaker ID] [--since YYYY-MM-DD] [--limit N] | show ID [lines]]")
async def sessions(ctx: commands.Context, *, args: str = ""):
    """Browse recordings or read a transcript by session ID in the terminal."""
    if not isinstance(ctx, TerminalContext):
        await ctx.send("Session archives are available only in the local terminal.")
        return
    words = args.split()
    root = config.settings.recordings_dir
    try:
        if words and words[0] == "show":
            if len(words) not in (2, 3) or (
                len(words) == 3 and (not re.fullmatch(r"[0-9]{1,4}", words[2]) or not 1 <= int(words[2]) <= 1000)
            ):
                raise ValueError("Use `sessions show <session ID> [lines from 1 to 1000]`.")
            session = await asyncio.to_thread(find_session, root, words[1])
            if session is None:
                await ctx.send("No recording found for that session ID.")
                return
            count = int(words[2]) if len(words) == 3 else 50
            text = ("Audio-only recording. Per-speaker WAVs are in the session directory." if session.audio_only
                    else await asyncio.to_thread(transcript_tail, session.channel_id, count, session.transcript))
            detail = text or "No transcription lines yet."
            detail += await asyncio.to_thread(_session_timeline_text, session.directory)
            await ctx.send(f"{session.directory.name} · {await session_status(session)}\n{detail}")
            return

        filters = parse_listing(words[1:] if words and words[0] == "list" else words)
        entries = await asyncio.to_thread(list_sessions, root, **filters)
    except ValueError as error:
        await ctx.send(f"Invalid session arguments: {error}")
        return
    except OSError:
        logger.warning("Could not read the local recording archive", exc_info=True)
        await ctx.send("Couldn't read the recording archive.")
        return

    lines = [
        f"{session.directory.name} · {await session_status(session)} · channel {session.channel_id}"
        + (" · audio only" if session.audio_only else "")
        for session in entries
    ]
    await _send_lines(ctx, "Recording sessions (newest first)", lines or ["No matching recordings."])


async def _session_directory(ctx, session_id):
    if session_id:
        session = await asyncio.to_thread(find_session, config.settings.recordings_dir, session_id)
        if session is None:
            raise ValueError("No recording found for that session ID.")
        return session
    voice = voice_in_context(ctx)
    if voice is not None and voice.recording is not None:
        return voice.recording
    if isinstance(ctx, TerminalContext) and last_terminal_recording is not None:
        session = await asyncio.to_thread(
            find_session, config.settings.recordings_dir, last_terminal_recording.name,
        )
        if session is not None:
            return session
    raise ValueError("Choose a session with `sessions`, or pass its ID.")


@bot.command(usage="[session ID] [srt|vtt|json]")
async def export(ctx: commands.Context, *, args: str = ""):
    """Export a recording as SRT, WebVTT, or JSON with timestamps and markers."""
    words = args.split()
    fmt = "srt"
    if words and words[-1].lower() in EXPORT_FORMATS:
        fmt = words.pop().lower()
    if len(words) > 1:
        await ctx.send(f"Usage: `{COMMAND_PREFIX}export [session ID] [srt|vtt|json]`.")
        return
    try:
        session = await _session_directory(ctx, words[0] if words else None)
        filename, text = await asyncio.to_thread(
            export_text, session.directory, fmt, session_id=session.directory.name,
        )
        await asyncio.to_thread(atomic_write_text, session.directory / filename, text)
    except (OSError, ValueError) as error:
        await ctx.send(f"Couldn't export this session: {error}")
        return
    if isinstance(ctx, TerminalContext):
        await ctx.send(f"Exported **{filename}** to `{session.directory / filename}`.")
    elif session.channel_id != ctx.channel.id:
        await ctx.send(f"Saved **{filename}** locally. Attachments are only sent in the recording's channel.")
    else:
        await ctx.send(
            file=discord.File(io.BytesIO(text.encode("utf-8")), filename=filename),
            content=f"Exported {fmt.upper()} for `{session.directory.name}`.",
        )


@bot.command(usage="[session ID] [--model M] [--language L] [--speaker ID] [--from TIME] [--to TIME]")
async def retranscribe(ctx: commands.Context, *, args: str = ""):
    """Retranscribe archived speaker WAVs with another model, language, or range."""
    try:
        options = parse_retranscribe(args.split(), config.settings.whisper_model)
    except ValueError as error:
        await ctx.send(
            f"Invalid retranscription options: {error}\n"
            f"Usage: `{COMMAND_PREFIX}retranscribe [session ID] [--model M] [--language L] "
            "[--speaker ID] [--from TIME] [--to TIME]`."
        )
        return
    session_id = options.pop("session")
    try:
        session = await _session_directory(ctx, session_id)
    except ValueError as error:
        await ctx.send(str(error))
        return
    if not hasattr(session, "status") or await session_status(session) in ("active", "finalizing"):
        await ctx.send("Stop the active recording before retranscribing it.")
        return
    try:
        options["language"] = config.normalize_whisper_language(options["language"])
    except ValueError as error:
        await ctx.send(str(error))
        return
    if options["model"].endswith(".en") and options["language"] not in ("en", "auto"):
        await ctx.send(f"`{options['model']}` is an English-only model and cannot transcribe `{options['language']}`.")
        return
    if options["model"].endswith(".en"):
        options["language"] = "en"
    try:
        # Validate the archive and range before loading or reserving a model.
        await asyncio.to_thread(
            validate_retranscription, session, speaker=options["speaker"],
            start=options["start"], end=options["end"],
        )
    except (OSError, ValueError) as error:
        await ctx.send(str(error))
        return
    try:
        await asyncio.to_thread(prepare_model, options["model"])
    except (ValueError, WhisperBackendError) as error:
        await ctx.send(str(error))
        return
    await ctx.send(
        f"Retranscribing `{session.directory.name}` with `{options['model']}` "
        f"(language: `{options['language']}`). This runs locally and can take a while."
    )
    try:
        result = await asyncio.to_thread(retranscribe_session, session, **options)
    except (OSError, ValueError, WhisperBackendError) as error:
        await ctx.send(f"Retranscription failed: {error}")
        return
    except Exception:
        logger.exception("Retranscription failed for %s", session.directory.name)
        await ctx.send("Retranscription failed. Check the bot log for details.")
        return
    if isinstance(ctx, TerminalContext):
        await ctx.send(
            f"Retranscribed {result.segments} segments into `{result.directory}` "
            f"(model `{options['model']}`, language `{options['language']}`)."
        )
    else:
        await ctx.send(
            f"Retranscribed {result.segments} segments into `{RETRANSCRIPTIONS}/{result.tag}`."
        )


def conversation_recording(ctx):
    voice = voice_in_context(ctx)
    recording = voice.recording if voice is not None else None
    if recording is not None:
        return recording.channel_id, recording
    # The shared voice fallback is for a live recording. Archive history still
    # follows the conversation's route, even if another call is connected.
    voice = conversation_voice(ctx)
    channel_id = getattr(getattr(voice, "channel", None), "id", None)
    if channel_id is None:
        channel_id = ctx.channel.id
        if ctx.author.id == ctx.bot.user.id:
            channel_id = last_recorded_channel.get(channel_id, channel_id)
    return channel_id, None


@bot.command(usage="n", ignore_extra=False)
async def log(ctx: commands.Context, n: int):
    """Show the last n transcript lines. Zero or negative integers return no lines."""
    if n <= 0:
        await ctx.send("No lines requested.")
        return
    recording = None
    if isinstance(ctx, TerminalContext):
        voice = voice_in_context(ctx)
        recording = voice.recording if voice else None
        if recording is not None:
            path = recording.transcript_path
        else:
            # The terminal keeps its own history, so switching :use selection or
            # leaving voice does not hide the recording that just finished.
            directory = last_terminal_recording
            path = directory / "transcript.txt" if directory is not None else None
            if directory is not None and (directory / AUDIO_ONLY_MARKER).is_file():
                await ctx.send("This recording is audio only and has no transcript.")
                return
        if path is None or not path.is_file():
            await ctx.send("No terminal recording found yet.")
            return
        text = await asyncio.to_thread(transcript_tail, 0, n, path)
    else:
        channel_id, recording = conversation_recording(ctx)
        if recording is not None and recording.audio_only:
            await ctx.send("This recording is audio only and has no transcript.")
            return
        path = recording.transcript_path if recording else None
        text = await asyncio.to_thread(transcript_tail, channel_id, n, path)
    if text is None:
        await ctx.send("No recording found for this channel.")
    elif not text:
        await ctx.send("No transcription lines yet.")
    else:
        message = f"Transcript:\n{text}"
        if len(message.encode("utf-16-le")) <= 4000:  # Discord allows 2000 UTF-16 units.
            await ctx.send(message, allowed_mentions=discord.AllowedMentions.none())
        else:
            await ctx.send(file=discord.File(io.BytesIO(text.encode("utf-8")), filename="transcript.txt"))


def rolling_content(text):
    header = "Rolling transcript:\n"
    if not text:
        return header + "No transcription lines yet."
    remaining = 4000 - len(header.encode("utf-16-le"))
    lines = []
    for line in reversed(text.split("\n")):
        encoded = line.encode("utf-16-le")
        if len(encoded) > remaining:
            if not lines:
                lines.append(encoded[:remaining - 2].decode("utf-16-le", errors="ignore") + "…")
            break
        lines.append(line)
        remaining -= len(encoded) + 2  # Include the separator before the next line.
    return header + "\n".join(reversed(lines))


async def update_rolling(bot, chat_id, message, recording, size, changed, content):
    try:
        while True:
            await changed.wait()
            changed = recording.transcript_changed
            finished = recording.transcript_finished
            text = await asyncio.to_thread(transcript_tail, recording.channel_id, size, recording.transcript_path)
            updated = rolling_content(text)
            if updated != content:
                try:
                    await message.edit(content=updated, allowed_mentions=discord.AllowedMentions.none())
                except (discord.NotFound, discord.Forbidden):
                    return
                except discord.HTTPException:
                    logger.warning("Could not update rolling transcript (chat=%s)", chat_id, exc_info=True)
                else:
                    content = updated
            if finished:
                return
    except (OSError, UnicodeError):
        logger.warning("Could not read rolling transcript (chat=%s)", chat_id, exc_info=True)
    finally:
        if bot.rolling_tasks.get(chat_id) is asyncio.current_task():
            del bot.rolling_tasks[chat_id]


@bot.command(usage="[size=15]", ignore_extra=False, extras={"discord_only": True})
async def rolling(ctx: commands.Context, size: int = 15):
    """Display the latest transcript lines in a message that updates as you record."""
    if size <= 0:
        await ctx.send("Rolling transcript size must be a positive integer.")
        return
    channel_id, recording = conversation_recording(ctx)
    if recording is not None and recording.audio_only:
        await ctx.send("This recording is audio only and has no transcript.")
        return
    # No Discord message can show more than this many lines.
    size = min(size, 2000)
    path = recording.transcript_path if recording else None
    changed = recording.transcript_changed if recording and not recording.transcript_finished else None
    text = await asyncio.to_thread(transcript_tail, channel_id, size, path)
    if text is None:
        await ctx.send("No recording found for this channel.")
        return
    content = rolling_content(text)
    message = await ctx.send(content, delete_after=None, allowed_mentions=discord.AllowedMentions.none())
    chat_id = ctx.channel.id
    previous = ctx.bot.rolling_tasks.pop(chat_id, None)
    if previous is not None:
        previous.cancel()
    if changed is not None:
        ctx.bot.rolling_tasks[chat_id] = asyncio.create_task(
            update_rolling(ctx.bot, chat_id, message, recording, size, changed, content)
        )


@bot.command()
async def stop(ctx: commands.Context):
    """Save the recording and transcript without leaving voice."""
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if voice in preparing_recording and not voice.recording:
            preparing_recording[voice] = False
            await ctx.send("Cancelled the pending recording.")
            return
        if not voice or not voice.recording:
            await ctx.send("No recording is active here.")
            return
        recording = voice.recording
        finishing = voice.stop_recording()
    await asyncio.shield(finishing)
    logger.debug("Recording finalized (chat=%s)", ctx.channel.id)
    name = recording.directory.name
    output = f"WAV tracks: `{name}`" if recording.audio_only else f"Transcript: `{name}/transcript.txt`"
    message = f"Recording finished. {output} under the recordings directory."
    if recording.wav_dropped_bytes:
        dropped = recording.wav_dropped_bytes / PCM_BYTES_PER_SECOND
        message += f" The WAV write backlog was full; {dropped:.1f}s of combined speaker audio was not saved to WAV."
    await ctx.send(message)


@bot.command()
async def leave(ctx: commands.Context):
    """Disconnect the voice connection controlled from this conversation."""
    lock = voice_lifecycle_lock(voice=voice_in_context(ctx), guild=ctx.guild)
    async with lock:
        voice = voice_in_context(ctx)
        if voice is None:
            response = "There is no active voice connection here."
        else:
            channel_id = getattr(voice.channel, "id", None)
            finishing = voice.recording is not None or (
                voice.finishing is not None and not voice.finishing.done()
            )
            _discard_queue(voice)
            await voice.disconnect()
            logger.debug("Voice left (chat=%s, channel=%s)", ctx.channel.id, channel_id)
            response = "Disconnected from voice."
            if finishing:
                response += " The recording keeps finishing in the background."

    await ctx.send(response)


@bot.event
async def on_command_error(ctx: commands.Context, error: commands.CommandError):
    if isinstance(error, commands.CommandNotFound):
        return
    logger.debug("Command failed: %s (%s, chat=%s)", ctx.command, type(error).__name__, ctx.channel.id)
    if isinstance(error, commands.NoPrivateMessage):
        await ctx.send("Use this command in a server text channel.")
    elif ctx.command is log and isinstance(error, commands.UserInputError):
        await ctx.send(f"Usage: `{COMMAND_PREFIX}log n`, where `n` is an integer.")
    elif ctx.command is rolling and isinstance(error, commands.UserInputError):
        await ctx.send(f"Usage: `{COMMAND_PREFIX}rolling [size]`, where `size` is a positive integer (default 15).")
    elif isinstance(error, (commands.MissingRequiredArgument, commands.BadArgument)):
        await ctx.send(
            f"Usage: `{COMMAND_PREFIX}join [voice channel]` in a server, "
            f"or `{COMMAND_PREFIX}join` in a DM or group DM."
        )
    elif isinstance(error, commands.CommandInvokeError):
        if isinstance(error.original, asyncio.TimeoutError):
            await ctx.send("The voice operation timed out.")
        elif isinstance(error.original, discord.Forbidden):
            await ctx.send("Discord denied permission for that operation.")
        else:
            logger.error("Command %s failed", ctx.command, exc_info=error.original)
            await ctx.send("Command failed. Check the terminal for details.")
    else:
        logger.error("Command %s failed", ctx.command, exc_info=error)


def run(token):
    """Configure logging and hand control to the Discord client."""
    if config.settings.tui:
        from .tui import LiveConsole, TerminalLogHandler

        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s", handlers=[TerminalLogHandler()])
    else:
        logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("faster_whisper").addFilter(_SkipWhisperChunkLog())
    logging.getLogger("transformers.generation.utils").addFilter(_SKIP_WHISPER_GENERATION_WARNING)
    # terrible hack.. im sick of it though
    logging.getLogger("faster_whisper").disabled=True
    if config.settings.debug:
        logger.setLevel(logging.DEBUG)
    if config.settings.interactive or config.settings.tui:
        from .terminal import run_terminal

        dashboard = LiveConsole(bot, COMMAND_PREFIX) if config.settings.tui else None
        run_console = dashboard.run_live if dashboard is not None else None
        try:
            asyncio.run(run_terminal(bot, token, COMMAND_PREFIX, run_console=run_console))
        except KeyboardInterrupt:
            pass
    else:
        bot.run(token, log_handler=None)
