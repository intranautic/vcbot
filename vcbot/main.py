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
from functools import partial
from weakref import WeakValueDictionary

import discord
import yt_dlp
from discord.ext import commands

from . import config
from .speech import (
    VOICE_PATTERN,
    available_voices,
    is_url_target,
    load_audio_file,
    load_audio_stream,
    synthesize_speech,
)
from .transcription import (
    TranscribingVoiceClient,
    prepare_model,
    recording_models,
    transcript_tail,
)
from .whisper_backend import WhisperBackendError, _SkipWhisperChunkLog, gpu_status

logger = logging.getLogger(__name__)


COMMAND_PREFIX = config.settings.prefix


def command_prefix(client, message):
    if message.author.id == client.user.id and message.content.startswith(COMMAND_PREFIX):
        return COMMAND_PREFIX
    # Only expose the exact TTS command after a mention of this account.
    mention = re.match(rf"<@!?{client.user.id}>\s*{re.escape(COMMAND_PREFIX)}(?=tts(?:\s|$))", message.content)
    return mention.group() if mention else []


class EphemeralContext(commands.Context):
    async def send(self, content=None, **kwargs):
        kwargs.setdefault("delete_after", config.settings.reply_delete_after)
        return await super().send(content, **kwargs)


class EphemeralHelpCommand(commands.DefaultHelpCommand):
    def get_destination(self):
        return self.context


class SelfBot(commands.Bot):
    async def get_context(self, message, /, *, cls=EphemeralContext):
        return await super().get_context(message, cls=cls)


bot = SelfBot(
    command_prefix=command_prefix,
    help_command=EphemeralHelpCommand(),
    user_bot=True,
)
voice_lock = asyncio.Lock()
preparing_playback = set()
preparing_recording = {}
last_recorded_channel = {}
remote_voice_clients = WeakValueDictionary()
vad_default = config.settings.whisper_vad


def remote_voice_in_context(ctx):
    # Mentioned TTS can only use a connection local to the conversation.
    if ctx.author.id != ctx.bot.user.id:
        return None
    voice = remote_voice_clients.get(ctx.channel.id)
    if voice is not None and voice.guild is not None and voice.guild.voice_client is voice:
        return voice
    remote_voice_clients.pop(ctx.channel.id, None)
    return None


def voice_in_context(ctx):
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


def join_hint(ctx):
    usage = "join [name, mention, or channel ID]" if ctx.guild else "join"
    return f"No active voice connection here. Use `{COMMAND_PREFIX}{usage}` to connect."


def voice_destination(ctx, channel):
    if getattr(channel, "guild", None) is not None:
        return channel.mention if channel.guild == ctx.guild else f"<{channel.jump_url}>"
    if isinstance(channel, discord.GroupChannel):
        return "this group DM call"
    return "this DM call"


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


async def start_playback(ctx, load_source, *, signal_type, busy_message, missing_message=None):
    """Reserve one playback slot while the source is prepared off the event loop."""
    async with voice_lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected():
            raise ValueError(missing_message or join_hint(ctx))
        if voice in preparing_playback or voice.is_playing() or voice.is_paused():
            raise ValueError(busy_message)
        channel_id = voice.channel.id
        preparing_playback.add(voice)

    source = None
    try:
        preparation = asyncio.create_task(asyncio.to_thread(load_source))
        try:
            source = await asyncio.shield(preparation)
        except asyncio.CancelledError:
            preparation.add_done_callback(_discard_prepared_audio)
            raise
        async with voice_lock:
            if voice_in_context(ctx) is not voice or not voice.is_connected() or voice.channel.id != channel_id:
                raise ValueError("The voice connection changed. Join voice here and retry.")
            def after_playback(error):
                if error is not None:
                    logger.error("Playback failed (channel=%s)", channel_id, exc_info=error)
                else:
                    logger.debug("Playback ended (channel=%s)", channel_id)

            await prepare_playback(ctx, voice)
            voice.play(source, signal_type=signal_type, after=after_playback)
            logger.debug("Playback started (channel=%s)", channel_id)
            playing_source, source = source, None
            return playing_source
    finally:
        preparing_playback.discard(voice)
        if source is not None:
            source.cleanup()


@bot.event
async def on_ready():
    logger.info("Discord gateway ready")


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


@bot.command(usage="[voice channel or link | server_id channel_id]")
async def join(ctx: commands.Context, *, target: str = ""):
    """Join this private call or a server voice channel by link, name, mention, or IDs."""
    target = target.strip()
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
            await ctx.send(f"Use `{COMMAND_PREFIX}join` in a direct message or group DM.")
            return
        if target and (not re.fullmatch(r"[0-9]{1,20}", target) or int(target) != channel.id):
            await ctx.send(f"Send `{COMMAND_PREFIX}join` in the conversation whose call you want to join.")
            return
        guild = None
        options = {"ring": False}

    async with voice_lock:
        voice = guild.voice_client if guild else ctx.bot.voice_client
        if voice and (getattr(voice.channel, "id", None) != channel.id or not voice.is_connected()):
            await voice.disconnect(force=True)
            voice = None
        if voice is None:
            voice = await channel.connect(
                cls=TranscribingVoiceClient, timeout=config.settings.voice_timeout, **options,
            )
        if guild is not None and guild != ctx.guild:
            remote_voice_clients[ctx.channel.id] = voice
        else:
            remote_voice_clients.pop(ctx.channel.id, None)
        logger.debug("Voice joined (chat=%s, target=%s)", ctx.channel.id, channel.id)

    record_hint = f"Use `{COMMAND_PREFIX}record`"
    if guild is not None and guild != ctx.guild:
        record_hint += " here or in the destination server"
    await ctx.send(f"Connected to {voice_destination(ctx, channel)}. {record_hint} to begin recording.")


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
        route = "Remote join" if voice.guild is not None and voice.guild != ctx.guild else "Local"
        playback = "Idle"
        if voice in preparing_playback:
            playback = "Preparing"
        elif voice.is_paused():
            playback = "Paused"
        elif voice.is_playing():
            playback = "Playing"
        recording = "Off"
        if voice.recording is not None:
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


@bot.command()
async def play(ctx: commands.Context, *, query: str = ""):
    """Play a YouTube or SoundCloud link, or a local audio file, in voice."""
    target = query.strip()
    if not target:
        await ctx.send(f"Usage: `{COMMAND_PREFIX}play <youtube_or_soundcloud_url_or_file_path>`.")
        return

    try:
        is_link = is_url_target(target)
        loader = load_audio_stream if is_link else load_audio_file
        source = await start_playback(
            ctx,
            partial(loader, target),
            signal_type="music" if is_link else "voice",
            busy_message=(
                "Audio is already playing or being prepared here. "
                f"Use `{COMMAND_PREFIX}skip` to stop active playback."
            ),
        )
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

    if is_link and getattr(source, "title", None):
        await ctx.send(f"Playing **{source.title}**.", allowed_mentions=discord.AllowedMentions.none())


@bot.command()
async def pause(ctx: commands.Context):
    """Pause the current voice playback."""
    async with voice_lock:
        voice = voice_in_context(ctx)
        if not voice or not voice.is_connected() or not voice.is_playing():
            await ctx.send("No audio is currently playing here.")
            return
        voice.pause()
    await ctx.send(f"Paused playback. Use `{COMMAND_PREFIX}resume` to continue.")


@bot.command()
async def resume(ctx: commands.Context):
    """Resume paused voice playback."""
    async with voice_lock:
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
    async with voice_lock:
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
    f"Example: `{COMMAND_PREFIX}record --language en --vad turbo`."
)


def _parse_record_options(raw: str | None):
    model_name = None
    language = config.settings.whisper_language
    vad = vad_default
    tokens = (raw or "").strip().split()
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
async def record(ctx: commands.Context, *, model: str = None):
    """Record with optional overrides for the configured Whisper model, language, and VAD."""
    parsed, error_message = _parse_record_options(model)
    if error_message:
        await ctx.send(error_message)
        return
    model_name, language, vad = parsed
    if model_name.endswith(".en") and language not in ("en", "auto"):
        await ctx.send(
            f"Whisper `{model_name}` is an English-only model and cannot transcribe `{language}`. "
            "Use `--language en` or a multilingual model."
        )
        return
    if model_name.endswith(".en"):
        language = "en"

    async with voice_lock:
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
            device = await asyncio.to_thread(prepare_model, model_name)
        except (ValueError, WhisperBackendError) as error:
            if preparing_recording[voice]:
                await ctx.send(str(error))
            return
        async with voice_lock:
            if not preparing_recording[voice]:
                return
            if not voice.is_connected() or voice_in_context(ctx) is not voice or voice.channel.id != channel_id:
                await ctx.send("The voice connection changed while Whisper was loading. Join voice here and retry.")
                return
            session = voice.start_recording(model_name, language=language, vad=vad)
            last_recorded_channel[ctx.channel.id] = voice.channel.id
            destination = voice_destination(ctx, voice.channel)
            logger.debug(
                "Recording started (channel=%s, model=%s, language=%s, vad=%s, device=%s)",
                channel_id, model_name, language, vad, device,
            )
    finally:
        preparing_recording.pop(voice, None)
    await ctx.send(
        f"Recording audio and transcribing {destination} with Whisper `{model_name}` "
        f"(language: `{language}`, VAD: {'on' if vad else 'off'}) on `{device}` "
        f"(global Whisper limit: {session.streams.max_streams}). "
        f"Output session: `{session.directory.name}`. Use `{COMMAND_PREFIX}stop` to finish.",
    )


@bot.command()
async def vad(ctx: commands.Context):
    """Toggle voice activity detection for the active recording and later ones."""
    global vad_default
    async with voice_lock:
        voice = voice_in_context(ctx)
        recording = voice.recording if voice is not None else None
        enabled = not (recording.vad if recording is not None else vad_default)
        vad_default = enabled
        if recording is not None:
            recording.set_vad(enabled)
    if recording is not None:
        await ctx.send(f"VAD {'on' if enabled else 'off'} for the current recording.")
    else:
        await ctx.send(f"VAD {'on' if enabled else 'off'} for the next `{COMMAND_PREFIX}record`.")


@bot.command(usage="n", ignore_extra=False)
async def log(ctx: commands.Context, n: int):
    """Show the last n transcript lines. Zero or negative integers return no lines."""
    if n <= 0:
        await ctx.send("No lines requested.")
        return
    voice = voice_in_context(ctx)
    channel_id = getattr(getattr(voice, "channel", None), "id", None)
    if channel_id is None:
        channel_id = last_recorded_channel.get(ctx.channel.id, ctx.channel.id)
    recording = voice.recording if voice else None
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


@bot.command()
async def stop(ctx: commands.Context):
    """Save the recording and transcript without leaving voice."""
    async with voice_lock:
        voice = voice_in_context(ctx)
        if voice in preparing_recording and not voice.recording:
            preparing_recording[voice] = False
            await ctx.send("Cancelled the pending recording.")
            return
        if not voice or not voice.recording:
            await ctx.send("No recording is active here.")
            return
        directory = voice.recording.directory
        finishing = voice.stop_recording()
    await asyncio.shield(finishing)
    logger.debug("Recording finalized (chat=%s)", ctx.channel.id)
    await ctx.send(f"Recording finished. Transcript: `{directory.name}/transcript.txt` under the recordings directory.")


@bot.command()
async def leave(ctx: commands.Context):
    """Disconnect the voice connection controlled from this conversation."""
    async with voice_lock:
        voice = voice_in_context(ctx)
        if voice is None:
            response = "There is no active voice connection here."
        else:
            channel_id = getattr(voice.channel, "id", None)
            finishing = voice.recording is not None or (
                voice.finishing is not None and not voice.finishing.done()
            )
            await voice.disconnect()
            logger.debug("Voice left (chat=%s, channel=%s)", ctx.channel.id, channel_id)
            response = "Disconnected from voice."
            if finishing:
                response += " The transcript keeps finishing in the background."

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
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("faster_whisper").addFilter(_SkipWhisperChunkLog())
    # terrible hack.. im sick of it though
    logging.getLogger("faster_whisper").disabled=True
    if config.settings.debug:
        logger.setLevel(logging.DEBUG)
    bot.run(token, log_handler=None)
