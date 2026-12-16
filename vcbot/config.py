"""Startup settings for the selfbot."""

import argparse
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import __version__

DEFAULT_VOICE = "en-us"


def command_history_path():
    """Return the shared interactive/TUI prompt history path."""
    state_dir = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return state_dir / "vcbot" / "command-history"
VOICE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:\+[A-Za-z0-9_-]+)?")
WHISPER_LANGUAGES = {
    "af": "afrikaans",
    "am": "amharic",
    "ar": "arabic",
    "as": "assamese",
    "az": "azerbaijani",
    "ba": "bashkir",
    "be": "belarusian",
    "bg": "bulgarian",
    "bn": "bengali",
    "bo": "tibetan",
    "br": "breton",
    "bs": "bosnian",
    "ca": "catalan",
    "cs": "czech",
    "cy": "welsh",
    "da": "danish",
    "de": "german",
    "el": "greek",
    "en": "english",
    "es": "spanish",
    "et": "estonian",
    "eu": "basque",
    "fa": "persian",
    "fi": "finnish",
    "fo": "faroese",
    "fr": "french",
    "gl": "galician",
    "gu": "gujarati",
    "ha": "hausa",
    "haw": "hawaiian",
    "he": "hebrew",
    "hi": "hindi",
    "hr": "croatian",
    "ht": "haitian creole",
    "hu": "hungarian",
    "hy": "armenian",
    "id": "indonesian",
    "is": "icelandic",
    "it": "italian",
    "ja": "japanese",
    "jw": "javanese",
    "ka": "georgian",
    "kk": "kazakh",
    "km": "khmer",
    "kn": "kannada",
    "ko": "korean",
    "la": "latin",
    "lb": "luxembourgish",
    "ln": "lingala",
    "lo": "lao",
    "lt": "lithuanian",
    "lv": "latvian",
    "mg": "malagasy",
    "mi": "maori",
    "mk": "macedonian",
    "ml": "malayalam",
    "mn": "mongolian",
    "mr": "marathi",
    "ms": "malay",
    "mt": "maltese",
    "my": "myanmar",
    "ne": "nepali",
    "nl": "dutch",
    "nn": "nynorsk",
    "no": "norwegian",
    "oc": "occitan",
    "pa": "punjabi",
    "pl": "polish",
    "ps": "pashto",
    "pt": "portuguese",
    "ro": "romanian",
    "ru": "russian",
    "sa": "sanskrit",
    "sd": "sindhi",
    "si": "sinhala",
    "sk": "slovak",
    "sl": "slovenian",
    "sn": "shona",
    "so": "somali",
    "sq": "albanian",
    "sr": "serbian",
    "su": "sundanese",
    "sv": "swedish",
    "sw": "swahili",
    "ta": "tamil",
    "te": "telugu",
    "tg": "tajik",
    "th": "thai",
    "tk": "turkmen",
    "tl": "tagalog",
    "tr": "turkish",
    "tt": "tatar",
    "uk": "ukrainian",
    "ur": "urdu",
    "uz": "uzbek",
    "vi": "vietnamese",
    "yi": "yidish",
    "yo": "yoruba",
    "yue": "cantonese",
    "zh": "chinese",
}
WHISPER_LANGUAGE_ALIASES = {
    **{name: code for code, name in WHISPER_LANGUAGES.items()},
    "burmese": "my",
    "castilian": "es",
    "flemish": "nl",
    "haitian": "ht",
    "letzeburgesch": "lb",
    "mandarin": "zh",
    "moldavian": "ro",
    "moldovan": "ro",
    "panjabi": "pa",
    "pushto": "ps",
    "sinhalese": "si",
    "valencian": "ca",
    "yiddish": "yi",
}


def normalize_whisper_language(value):
    raw = (value or "").strip().lower()
    if not raw or raw == "auto":
        return "auto"
    base = raw.replace("_", "-").split("-", 1)[0]
    for candidate in (raw, base):
        if candidate in WHISPER_LANGUAGES:
            return candidate
        if candidate in WHISPER_LANGUAGE_ALIASES:
            return WHISPER_LANGUAGE_ALIASES[candidate]
    raise ValueError(
        f"Unknown Whisper language `{value}`. Use `auto` or a Whisper language code like `en`, `es`, `fr`, "
        "`de`, `ja`, or `zh`."
    )


@dataclass(frozen=True)
class Settings:
    prefix: str = ">"
    interactive: bool = False
    tui: bool = False
    reply_delete_after: float = 60
    tts_voice: str = DEFAULT_VOICE
    tts_speed: int | None = None
    tts_pitch: int | None = None
    tts_amplitude: int | None = None
    voice_timeout: float = 20
    recordings_dir: Path | None = None
    whisper_model: str = "large-v3-turbo"
    whisper_language: str = "en"
    whisper_vad: bool = False
    whisper_backend: str = "auto"
    whisper_streams: int | None = None
    whisper_workers: int | None = None
    whisper_vram_percent: int = 75
    whisper_buffer_seconds: float | None = None
    whisper_push_ratio: float = 2
    whisper_chunk_seconds: int = 2
    whisper_pause_seconds: float = 1
    preload_model: bool = False
    whisper_idle_seconds: float | None = None
    debug: bool = False


settings = Settings()


def worker_count():
    """Default to the logical CPUs available to this process, capped at 32."""
    if settings.whisper_workers is not None:
        return settings.whisper_workers
    if hasattr(os, "process_cpu_count"):
        count = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count()
    return min(32, count or 1)


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive whole number")
    return number


def _positive_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than zero")
    return seconds


def _push_ratio(value):
    ratio = float(value)
    if not math.isfinite(ratio) or ratio < 1:
        raise argparse.ArgumentTypeError("must be a finite number greater than or equal to 1")
    return ratio


def _bounded_int(minimum, maximum):
    def parse(value):
        number = int(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"must be a whole number from {minimum} to {maximum}")
        return number
    return parse


def _backend(value):
    value = value.strip().lower()
    if value not in ("auto", "cpu", "cuda", "rocm"):
        raise argparse.ArgumentTypeError("must be auto, cpu, cuda, or rocm")
    return value


def _prefix(value):
    if not value or not value.isprintable() or any(char.isspace() for char in value):
        raise argparse.ArgumentTypeError("must be nonempty and contain no whitespace or control characters")
    return value


def _voice(value):
    if not VOICE_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError("must be an eSpeak voice name, optionally with +variant")
    return value


def _whisper_language(value):
    try:
        return normalize_whisper_language(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def argument_parser():
    parser = argparse.ArgumentParser(
        prog="vcbot",
        description="Discord voice playback and local WhisperStreaming transcription.",
        epilog="Command-line options override environment variables, which override built-in defaults.",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    defaults = Settings()

    def add(*flags, env, dest, help, **kwargs):
        env_value = os.environ.get(env)
        default = env_value if env_value else getattr(defaults, dest, None)
        parser.add_argument(*flags, dest=dest, default=default, help=f"{help} [{env}]", **kwargs)

    add("--discord-user-token", "--token", env="DISCORD_USER_TOKEN", dest="token", metavar="TOKEN",
        help="Discord user token; prefer the environment variable to keep it out of process arguments.")
    console = parser.add_mutually_exclusive_group()
    console.add_argument("--interactive", action="store_true", help="Accept bot commands in this terminal.")
    console.add_argument("--tui", action="store_true", help="Open the live Textual dashboard and command console.")
    add("--prefix", env="SELFBOT_PREFIX", dest="prefix", type=_prefix,
        help="Chat command prefix (default: >).")
    add("--reply-delete-after", env="SELFBOT_REPLY_DELETE_AFTER", dest="reply_delete_after",
        type=_positive_seconds, metavar="SECONDS", help="Time before deleting replies (default: 20).")
    add("--tts-voice", env="SELFBOT_TTS_VOICE", dest="tts_voice", type=_voice,
        help="Default eSpeak voice (default: en-us+whisper).")
    add("--tts-speed", env="SELFBOT_TTS_SPEED", dest="tts_speed", type=_bounded_int(80, 450),
        metavar="80-450", help="Default TTS speed in words per minute.")
    add("--tts-pitch", env="SELFBOT_TTS_PITCH", dest="tts_pitch", type=_bounded_int(0, 99),
        metavar="0-99", help="Default TTS pitch.")
    add("--tts-amplitude", env="SELFBOT_TTS_AMPLITUDE", dest="tts_amplitude", type=_bounded_int(0, 200),
        metavar="0-200", help="Default TTS amplitude.")
    add("--voice-timeout", env="SELFBOT_VOICE_TIMEOUT", dest="voice_timeout",
        type=_positive_seconds, metavar="SECONDS", help="Voice connection timeout (default: 20).")
    add("--recordings-dir", env="SELFBOT_RECORDINGS_DIR", dest="recordings_dir", type=Path,
        metavar="PATH", help="Recording and transcript directory (default: ./recordings).")
    add("--whisper-model", env="WHISPER_MODEL", dest="whisper_model",
        type=lambda value: value.strip().lower() or defaults.whisper_model,
        help="Default transcription model (default: turbo).")
    add("--whisper-language", "--whisper-lang", env="WHISPER_LANGUAGE", dest="whisper_language",
        type=_whisper_language, metavar="CODE|auto",
        help="Default Whisper language code to skip per-chunk detection, or auto (default: en).")
    vad_env = os.getenv("WHISPER_VAD")
    parser.add_argument(
        "--whisper-vad", action=argparse.BooleanOptionalAction,
        default=defaults.whisper_vad if not vad_env else vad_env == "1",
        help="Run Silero VAD over each chunk to drop non-speech before transcription [WHISPER_VAD=1].",
    )
    add("--whisper-backend", "--whisper-device", env="WHISPER_BACKEND", dest="whisper_backend",
        type=_backend, metavar="{auto,cpu,cuda,rocm}", help="Local Whisper backend (default: auto).")
    add("--whisper-streams", env="WHISPER_STREAMS", dest="whisper_streams", type=_positive_int,
        metavar="COUNT", help="Maximum loaded or loading Whisper instances (default: 2 CPU / 4 CUDA / 1 ROCm).")
    add("--whisper-workers", env="WHISPER_WORKERS", dest="whisper_workers", type=_positive_int,
        metavar="COUNT", help="Transcription worker threads (default: available logical CPUs, up to 32).")
    add("--whisper-vram-percent", env="WHISPER_VRAM_PERCENT", dest="whisper_vram_percent",
        type=_bounded_int(1, 100), metavar="1-100", help="GPU VRAM budget percentage (default: 75).")
    add("--whisper-buffer-seconds", env="WHISPER_BUFFER_SECONDS", dest="whisper_buffer_seconds",
        type=_positive_seconds, metavar="SECONDS",
        help="Initial seconds of audio per push; grows while the previous push is still busy (default: 2).")
    add("--whisper-push-ratio", env="WHISPER_PUSH_RATIO", dest="whisper_push_ratio",
        type=_push_ratio, metavar="RATIO",
        help="Multiplier for the next push target while a speaker is backlogged (default: 2).")
    add("--whisper-chunk-seconds", env="WHISPER_CHUNK_SECONDS", dest="whisper_chunk_seconds",
        type=_bounded_int(1, 10), metavar="1-10",
        help="Legacy fixed base buffer; --whisper-buffer-seconds takes precedence (default: 2).")
    add("--whisper-pause-seconds", env="WHISPER_PAUSE_SECONDS", dest="whisper_pause_seconds",
        type=_positive_seconds, metavar="SECONDS", help="Silence before flushing a speaker (default: 1).")
    preload_env = os.getenv("WHISPER_PRELOAD_MODEL")
    parser.add_argument(
        "--preload-model", action=argparse.BooleanOptionalAction,
        default=defaults.preload_model if not preload_env else preload_env == "1",
        help="Load the configured Whisper model when the gateway becomes ready [WHISPER_PRELOAD_MODEL=1].",
    )
    add("--whisper-idle-seconds", env="WHISPER_IDLE_SECONDS", dest="whisper_idle_seconds",
        type=_positive_seconds, metavar="SECONDS",
        help="Evict pooled Whisper models after this much idle time (default: never).")
    parser.add_argument(
        "--debug", action=argparse.BooleanOptionalAction, default=os.getenv("SELFBOT_DEBUG") == "1",
        help="Enable local command and voice debug logging [SELFBOT_DEBUG=1].",
    )
    return parser


def parse_startup(parser, argv=None):
    values = vars(parser.parse_args(argv))
    token = (values.pop("token") or "").strip()
    if not token:
        parser.error("set DISCORD_USER_TOKEN or pass --discord-user-token")
    # An installed console script has no "beside the code" directory to fall back
    # on, so an unset --recordings-dir means ./recordings in the working directory.
    recordings_dir = values["recordings_dir"] or Path.cwd() / "recordings"
    try:
        values["recordings_dir"] = Path(recordings_dir).expanduser().absolute()
    except RuntimeError as error:
        parser.error(f"--recordings-dir: {error}")
    # argparse only applies `type` to command-line values, not to environment
    # defaults, so validate and canonicalize the language here as well.
    try:
        values["whisper_language"] = normalize_whisper_language(values["whisper_language"])
    except ValueError as error:
        parser.error(f"--whisper-language: {error}")
    if values["whisper_idle_seconds"] is not None:
        try:
            values["whisper_idle_seconds"] = _positive_seconds(values["whisper_idle_seconds"])
        except (ValueError, argparse.ArgumentTypeError) as error:
            parser.error(f"--whisper-idle-seconds: {error}")
    return token, Settings(**values)
