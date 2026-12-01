import audioop
import io
import re
import shlex
import shutil
import subprocess
import wave
from pathlib import Path
from urllib.parse import urlparse

import discord
import yt_dlp

from .config import DEFAULT_VOICE, VOICE_PATTERN

SUPPORTED_STREAM_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "youtube-nocookie.com",
    "soundcloud.com",
    "snd.sc",
    "soundcloud.app.goo.gl",
)
YTDL_OPTIONS = {
    "format": "bestaudio/best",
    "noplaylist": True,
    "playlist_items": "1",
    "quiet": True,
    "no_warnings": True,
}
FFMPEG_STREAM_BEFORE_OPTIONS = "-reconnect 1 -reconnect_streamed 1 -reconnect_delay_max 5 -nostdin"
PLAYBACK_CEILING = 10 ** (-6 / 20)
PCM_PEAK_LIMIT = round(32768 * PLAYBACK_CEILING)
TTS_RENDER_AMPLITUDE = 50
# Resample and downmix in float before limiting and converting to 16-bit PCM.
# Keep limiter latency compensated so short clips and final samples survive.
FFMPEG_AUDIO_FILTER = (
    "aresample=48000:osf=fltp:ochl=stereo:rematrix_maxval=1,"
    f"alimiter=limit={PLAYBACK_CEILING}:attack=5:release=50:level=false:latency=true"
)


def _find_espeak() -> str:
    executable = shutil.which("espeak-ng") or shutil.which("espeak")
    if not executable:
        raise FileNotFoundError("Install eSpeak NG or eSpeak and add its executable to PATH.")
    return executable


def _pad_stereo_pcm(stereo: bytes) -> discord.PCMAudio:
    # Discord drops partial 20 ms frames. Preserve the end of the utterance.
    padding = -len(stereo) % discord.opus.Encoder.FRAME_SIZE
    return discord.PCMAudio(io.BytesIO(stereo + bytes(padding)))


def _set_pcm_gain(samples: bytes, gain: float = 1.0) -> bytes:
    """Scale the whole clip only as much as needed to preserve peak headroom."""
    peak = audioop.max(samples, 2)
    if peak and peak * gain > PCM_PEAK_LIMIT:
        gain = (PCM_PEAK_LIMIT - 1) / peak  # Leave room for audioop's rounding.
    return samples if gain == 1.0 else audioop.mul(samples, 2, gain)


def synthesize_speech(
    text: str,
    voice: str = DEFAULT_VOICE,
    *,
    speed: int | None = None,
    pitch: int | None = None,
    amplitude: int | None = None,
) -> discord.PCMAudio:
    if speed is not None and not (80 <= speed <= 450):
        raise ValueError("Speed must be between 80 and 450 words per minute.")
    if pitch is not None and not (0 <= pitch <= 99):
        raise ValueError("Pitch must be between 0 and 99.")
    if amplitude is not None and not (0 <= amplitude <= 200):
        raise ValueError("Amplitude must be between 0 and 200.")

    executable = _find_espeak()
    # Synthesize quietly so eSpeak's own output stage never receives the
    # requested boost. Apply that boost with headroom after resampling.
    command = [
        executable, "--stdin", "--stdout", "-b", "1", "-v", voice,
        "-a", str(TTS_RENDER_AMPLITUDE),
    ]
    if speed is not None:
        command.extend(["-s", str(speed)])
    if pitch is not None:
        command.extend(["-p", str(pitch)])
    result = subprocess.run(
        command,
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
        timeout=20,
    )
    with wave.open(io.BytesIO(result.stdout), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Expected mono 16-bit PCM from eSpeak.")
        samples = wav.readframes(wav.getnframes())
        if not samples:
            raise ValueError("eSpeak returned no audio.")
        mono, _ = audioop.ratecv(samples, 2, 1, wav.getframerate(), 48000, None)

    gain = (100 if amplitude is None else amplitude) / TTS_RENDER_AMPLITUDE
    stereo = audioop.tostereo(_set_pcm_gain(mono, gain), 2, 1, 1)
    return _pad_stereo_pcm(stereo)


def available_voices() -> tuple[list[str], list[str]]:
    executable = _find_espeak()
    voices_out = subprocess.run(
        [executable, "--voices"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout
    variants_out = subprocess.run(
        [executable, "--voices=variant"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    ).stdout

    voices = set()
    for line in voices_out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and VOICE_PATTERN.fullmatch(parts[1]):
            voices.add(parts[1])
        for alias in re.findall(r"\(([A-Za-z0-9][A-Za-z0-9_-]*)\s+\d+\)", line):
            if VOICE_PATTERN.fullmatch(alias):
                voices.add(alias)

    variants = set()
    for line in variants_out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 5 and parts[4].startswith("!v/"):
            variant = parts[4][3:]
            if re.fullmatch(r"[A-Za-z0-9_-]+", variant):
                variants.add(variant)

    return sorted(voices), sorted(variants)


def load_audio_file(path: str | Path) -> discord.AudioSource:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f"Audio file not found: `{path}`.")

    ffmpeg = shutil.which("ffmpeg")
    if file_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(file_path), "rb") as wav:
                channels = wav.getnchannels()
                width = wav.getsampwidth()
                rate = wav.getframerate()
                if ffmpeg and wav.getnframes() > 30 * rate:
                    return _stream_local_file(file_path, ffmpeg)
                samples = wav.readframes(wav.getnframes())
            if not samples:
                raise ValueError("Audio file contains no samples.")
            if width == 1:
                samples = audioop.bias(samples, 1, -128)
                samples = audioop.lin2lin(samples, 1, 2)
            elif width != 2:
                samples = audioop.lin2lin(samples, width, 2)
            if channels == 1:
                samples = audioop.tostereo(samples, 2, 1, 1)
            elif channels != 2:
                raise ValueError("Unsupported channel count in WAV file.")
            if rate != 48000:
                samples, _ = audioop.ratecv(samples, 2, 2, rate, 48000, None)
            return _pad_stereo_pcm(_set_pcm_gain(samples))
        except (wave.Error, EOFError):
            pass

    if not ffmpeg:
        raise FileNotFoundError("Install ffmpeg and add it to PATH to play non-WAV audio files.")
    return _stream_local_file(file_path, ffmpeg)


def _stream_local_file(path, ffmpeg):
    source = StreamPCMAudio(
        str(path.resolve()), executable=ffmpeg, before_options="-nostdin -loglevel error",
        options=f"-vn -af {FFMPEG_AUDIO_FILTER}",
    )
    try:
        source.prime()
    except BaseException:
        source.cleanup()
        raise
    return source


class StreamPCMAudio(discord.FFmpegPCMAudio):
    def __init__(
        self,
        source: str,
        *,
        title: str | None = None,
        webpage_url: str | None = None,
        **kwargs,
    ):
        super().__init__(source, **kwargs)
        self.title = title
        self.webpage_url = webpage_url
        self._eof = False
        self._first_frame = None

    def prime(self):
        """Validate local input before handing it to the playback thread."""
        frame = self.read()
        if not frame:
            raise ValueError("Audio file produced no playable output.")
        self._first_frame = frame

    def read(self) -> bytes:
        if self._first_frame is not None:
            frame, self._first_frame = self._first_frame, None
            return frame
        if self._eof:
            return b""
        ret = self._stdout.read(discord.opus.Encoder.FRAME_SIZE)
        if not ret:
            self._eof = True
            return b""
        if len(ret) < discord.opus.Encoder.FRAME_SIZE:
            self._eof = True
            return ret + bytes(discord.opus.Encoder.FRAME_SIZE - len(ret))
        return ret


def _strip_angle_brackets(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("<") and cleaned.endswith(">"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _is_supported_stream_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.lower().rstrip(".")
    return any(host == domain or host.endswith(f".{domain}") for domain in SUPPORTED_STREAM_DOMAINS)


def is_url_target(target: str) -> bool:
    cleaned = _strip_angle_brackets(target)
    if not cleaned:
        return False
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() in ("http", "https"):
        return True
    if not parsed.scheme:
        candidate = urlparse(f"https://{cleaned}")
        if _is_supported_stream_host(candidate.hostname) and candidate.path not in ("", "/"):
            return not Path(cleaned).expanduser().is_file()
    return False


def normalize_stream_url(url: str) -> str:
    cleaned = _strip_angle_brackets(url)
    parsed = urlparse(cleaned)
    if not parsed.scheme:
        cleaned = f"https://{cleaned}"
        parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise ValueError("Provide a valid YouTube or SoundCloud URL.")
    if not _is_supported_stream_host(parsed.hostname):
        raise ValueError("Only YouTube and SoundCloud links are supported.")
    return cleaned


def load_audio_stream(url: str) -> StreamPCMAudio:
    normalized_url = normalize_stream_url(url)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("Install ffmpeg and add it to PATH to stream audio links.")

    with yt_dlp.YoutubeDL(YTDL_OPTIONS) as ydl:
        info = ydl.extract_info(normalized_url, download=False)
        if isinstance(info, dict) and "entries" in info:
            info = next((entry for entry in (info.get("entries") or ()) if entry), None)

    if not isinstance(info, dict):
        raise ValueError("No playable audio stream was found at that link.")

    stream_url = info.get("url")
    headers = info.get("http_headers") or {}
    if not stream_url:
        for fmt in info.get("requested_formats") or []:
            if fmt.get("acodec") != "none" and fmt.get("url"):
                stream_url = fmt["url"]
                headers = fmt.get("http_headers") or headers
                break
    if not stream_url:
        for fmt in reversed(info.get("formats") or []):
            if fmt.get("acodec") != "none" and fmt.get("url"):
                stream_url = fmt["url"]
                headers = fmt.get("http_headers") or headers
                break
    if not stream_url:
        raise ValueError("No playable audio stream was found at that link.")

    before_options = FFMPEG_STREAM_BEFORE_OPTIONS
    if headers:
        header_blob = "".join(f"{key}: {value}\r\n" for key, value in headers.items())
        before_options = f"-headers {shlex.quote(header_blob)} {before_options}"

    return StreamPCMAudio(
        stream_url,
        executable=ffmpeg,
        before_options=before_options,
        options=f"-vn -af {FFMPEG_AUDIO_FILTER}",
        title=info.get("title") or normalized_url,
        webpage_url=info.get("webpage_url") or normalized_url,
    )
