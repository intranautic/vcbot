"""Timestamped session metadata, markers, and transcript exports."""

import argparse
import errno
import json
import math
import re
import shutil
import tempfile
import threading
import wave
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from faster_whisper.vad import get_speech_timestamps
from scipy.signal import resample_poly

from . import config
from .files import atomic_write_text

SEGMENTS_FILE = "segments.jsonl"
MARKERS_FILE = "markers.jsonl"
SPEAKERS_FILE = "speakers.json"
TIMELINE_FILE = "timeline.jsonl"
RETRANSCRIPTIONS = "retranscriptions"
EXPORT_FORMATS = ("srt", "vtt", "json")
WAV_RATE = 48000
WHISPER_RATE = 16000
RETRANSCRIPTION_BLOCK_SECONDS = 30.0


def append_jsonl(path, record):
    """Append one JSON record, creating the file and any parents as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


class JsonlLog:
    """Append-only JSON Lines file with a persistent, flushed handle."""

    def __init__(self, path):
        self.path = Path(path)
        self._file = None
        self._lock = threading.Lock()

    def append(self, record):
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            if self._file is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self.path.open("a", encoding="utf-8")
            self._file.write(line)
            self._file.flush()

    def close(self):
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


def _iter_jsonl(path):
    path = Path(path)
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    yield record
    except FileNotFoundError:
        return


def read_segments(directory):
    return list(_iter_jsonl(Path(directory) / SEGMENTS_FILE))


def iter_markers(directory):
    return _iter_jsonl(Path(directory) / MARKERS_FILE)


def read_markers(directory):
    return list(iter_markers(directory))


def _safe_int(value, default=None):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def read_timeline(directory):
    """Return ``speaker -> [(wav_seconds, capture_seconds, duration)]``."""
    timeline = {}
    for record in _iter_jsonl(Path(directory) / TIMELINE_FILE):
        speaker = _safe_int(record.get("speaker"))
        wav = _safe_float(record.get("wav"))
        capture = _safe_float(record.get("capture"))
        duration = _safe_float(record.get("duration"), 0.0)
        if speaker is None or wav is None or capture is None or duration is None or duration <= 0:
            continue
        timeline.setdefault(speaker, []).append((wav, capture, duration))
    for entries in timeline.values():
        entries.sort()
    return timeline


def capture_intervals(timeline, start, end):
    """Map a capture-time range onto contiguous WAV byte-time intervals."""
    pending = None
    for wav, capture, duration in timeline:
        finish = capture + duration
        low = max(start, capture)
        high = finish if end is None else min(end, finish)
        if high <= low:
            continue
        wav_low, wav_high = wav + (low - capture), wav + (high - capture)
        if pending is not None:
            capture_start, wav_start, wav_end, capture_end = pending
            # Ignore floating-point rounding noise, not missing audio.
            if abs(low - capture_end) < 1e-8 and abs(wav_low - wav_end) < 1e-8:
                pending = (capture_start, wav_start, wav_high, high)
                continue
            yield capture_start, wav_start, wav_end
        pending = (low, wav_low, wav_high, high)
    if pending is not None:
        yield pending[:3]


def capture_duration(directory, speakers, *, timeline=None):
    if timeline is None:
        timeline = read_timeline(directory)
    return max(
        (capture + duration for speaker in speakers for _, capture, duration in timeline.get(speaker, ())),
        default=0.0,
    )


def read_speakers(directory):
    try:
        names = json.loads((Path(directory) / SPEAKERS_FILE).read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return {}
    if not isinstance(names, dict):
        return {}
    clean = {}
    for user_id, name in names.items():
        try:
            clean[int(user_id)] = str(name)
        except (TypeError, ValueError):
            continue
    return clean


def write_speakers(directory, names):
    text = json.dumps({str(key): value for key, value in names.items()}, ensure_ascii=False)
    atomic_write_text(Path(directory) / SPEAKERS_FILE, text)


def format_timestamp(seconds):
    """Format a capture-relative offset as ``HH:MM:SS``."""
    seconds = _safe_float(seconds)
    if seconds is None:
        raise ValueError("Expected a finite timestamp.")
    hours, remainder = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _cue_time(seconds, separator):
    scaled = seconds * 1000
    milliseconds = round(scaled) if math.isfinite(scaled) else int(seconds) * 1000
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{milliseconds:03d}"


def _cue_text(text):
    return " ".join(str(text).split())


def _safe_float(value, default=None):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return number if math.isfinite(number) else default


def _marker_text(marker):
    kind = str(marker.get("kind") or "marker")
    label = _cue_text(marker.get("label") or "")
    if kind == "mark":
        return f"[mark] {label}".rstrip()
    if kind == "gap":
        return f"[gap] {label}".rstrip()
    return f"[{kind}] {label}".rstrip()


def _normalise_cues(segments, markers):
    cues = []
    for segment in segments:
        start = _safe_float(segment.get("start"))
        end = _safe_float(segment.get("end", start))
        if start is None or end is None:
            continue
        start = max(0.0, start)
        text = _cue_text(segment.get("text") or "")
        if not text:
            continue
        speaker = _cue_text(segment.get("name") or segment.get("speaker") or "")
        cues.append((start, max(end, start + 0.2), f"{speaker}: {text}" if speaker else text))
    for marker in markers:
        if str(marker.get("kind") or "") == "gap":
            # Packet gaps are diagnostics; keep them in JSON/timeline but out of subtitles.
            continue
        when = _safe_float(marker.get("time"))
        if when is None:
            continue
        when = max(0.0, when)
        text = _marker_text(marker)
        if not text or text == "[]":
            continue
        cues.append((when, when + 0.5, text))
    cues.sort(key=lambda cue: (cue[0], cue[1], cue[2]))
    return cues


def export_text(directory, fmt="srt", *, session_id=None):
    """Return ``(filename, text)`` for a timestamped transcript."""
    if fmt not in EXPORT_FORMATS:
        raise ValueError("Choose an export format: srt, vtt, or json.")
    directory = Path(directory)
    segments = read_segments(directory)
    markers = read_markers(directory)
    cues = _normalise_cues(segments, markers)
    if not cues:
        raise ValueError(
            "This session has no timestamped transcript to export. Record with Whisper first, "
            "or retranscribe it to create one."
        )
    if fmt == "json":
        clean_segments = []
        for segment in segments:
            start = _safe_float(segment.get("start"))
            if start is None:
                continue
            end = _safe_float(segment.get("end"), start)
            clean_segments.append({
                "start": max(0.0, start),
                "end": max(0.0, end),
                "speaker": segment.get("speaker"),
                "name": segment.get("name"),
                "text": segment.get("text", ""),
            })
        payload = {
            "session": session_id or directory.name,
            "segments": clean_segments,
            "markers": [marker for marker in markers if _safe_float(marker.get("time")) is not None],
        }
        return "transcript.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if fmt == "srt":
        blocks = ["\n".join([
            str(index),
            f"{_cue_time(start, ',')} --> {_cue_time(end, ',')}",
            text,
        ]) for index, (start, end, text) in enumerate(cues, 1)]
        return "transcript.srt", "\n\n".join(blocks) + ("\n" if blocks else "")
    blocks = ["WEBVTT"]
    if session_id:
        blocks.append(f"NOTE session {session_id}")
    blocks.extend(
        "\n".join([f"{_cue_time(start, '.')} --> {_cue_time(end, '.')}", text])
        for start, end, text in cues
    )
    return "transcript.vtt", "\n\n".join(blocks) + "\n"


def write_export(directory, fmt="srt", *, session_id=None):
    """Write an export beside the session and return its path."""
    filename, text = export_text(directory, fmt, session_id=session_id)
    path = Path(directory) / filename
    atomic_write_text(path, text)
    return path


def group_words(words, *, max_chars=84, max_duration=8.0, max_gap=1.5):
    """Group ``(start, end, text)`` words into readable timestamped lines."""
    groups = []
    current = []
    start = end = None

    def emit():
        nonlocal current, start, end
        text = "".join(word[2] for word in current).strip()
        if text:
            groups.append({"start": start, "end": end, "text": text})
        current = []
        start = end = None

    for begin, finish, text in words:
        try:
            begin, finish = float(begin), float(finish)
        except (TypeError, ValueError):
            continue
        if not text:
            continue
        if current and (begin - end > max_gap or begin - start > max_duration
                        or sum(len(word[2]) for word in current) + len(text) > max_chars):
            emit()
        if not current:
            start = begin
        current.append((begin, finish, text))
        end = finish
        if text.rstrip().endswith((".", "!", "?", "…")):
            emit()
    emit()
    return groups


def parse_offset(value):
    """Parse ``12``, ``1:23``, or ``1:02:03.5`` into seconds."""
    text = str(value).strip()
    if not text:
        raise ValueError("expected a time offset")
    if not re.fullmatch(r"[0-9]+(?::[0-9]{1,2}){0,2}(?:\.[0-9]+)?", text):
        raise ValueError(f"invalid time offset: {value}")
    parts = text.split(":")
    if len(parts) > 1 and any(len(part.split(".")[0]) > 2 for part in parts[1:]):
        raise ValueError(f"invalid time offset: {value}")
    # Minutes and seconds must be valid clock fields; a bare number is seconds.
    if len(parts) > 1 and any(float(part) >= 60 for part in parts[1:]):
        raise ValueError(f"invalid time offset: {value}")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    if not math.isfinite(seconds):
        raise ValueError("Time offset must be finite.")
    return seconds


def _wav_parts(directory, speaker):
    directory = Path(directory)
    base = directory / f"{speaker}.wav"
    parts = sorted(
        directory.glob(f"{speaker}.part[0-9][0-9][0-9][0-9].wav"),
        key=lambda path: int(path.stem.rsplit(".part", 1)[1]),
    )
    return ([base] if base.is_file() else []) + parts


def list_speakers(directory):
    speakers = set()
    for path in Path(directory).glob("*.wav"):
        match = re.fullmatch(r"([0-9]{1,20})(?:\.part[0-9]{4})?\.wav", path.name)
        if match:
            speakers.add(int(match.group(1)))
    return sorted(speakers)


def audio_duration(directory, speaker):
    total = 0
    rate = None
    for path in _wav_parts(directory, speaker):
        with wave.open(str(path), "rb") as wav:
            rate = wav.getframerate()
            total += wav.getnframes()
    return 0.0 if not rate else total / rate


def iter_audio_blocks(directory, speaker, start=0.0, end=None, *, block_seconds=RETRANSCRIPTION_BLOCK_SECONDS):
    """Yield ``(offset_seconds, mono16k)`` blocks across rotated speaker WAVs."""
    paths = _wav_parts(directory, speaker)
    if not paths:
        return
    with wave.open(str(paths[0]), "rb") as wav:
        rate = wav.getframerate()
        channels = wav.getnchannels()
        width = wav.getsampwidth()
    if width != 2 or channels not in (1, 2):
        raise ValueError("Retranscription needs 16-bit mono or stereo WAV files.")
    first = max(0, round(start * rate))
    last = None if end is None else max(first, round(end * rate))
    block_frames = max(1, round(block_seconds * rate))
    if last == first:
        return
    factor = math.gcd(WHISPER_RATE, rate)
    frame_bytes = width * channels
    buffers = bytearray()
    block_start = first
    position = 0
    for path in paths:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (rate, channels, width):
                raise ValueError(f"WAV format changes between parts: {path.name}")
            part_end = position + wav.getnframes()
            if part_end <= first:
                position = part_end
                continue
            if first > position:
                wav.setpos(first - position)
                position = first
            stop = part_end if last is None else min(part_end, last)
            while position < stop:
                frames = min(stop - position, block_frames - len(buffers) // frame_bytes)
                data = wav.readframes(frames)
                if len(data) != frames * frame_bytes:
                    raise ValueError(f"Truncated WAV data: {path.name}")
                buffers.extend(data)
                position += frames
                if len(buffers) == block_frames * frame_bytes:
                    yield block_start / rate, _resample_wav(buffers, channels, rate, factor)
                    buffers.clear()
                    block_start = position
        if last is not None and position >= last:
            break
    if buffers:
        yield block_start / rate, _resample_wav(buffers, channels, rate, factor)


def _resample_wav(pcm, channels, rate, factor):
    samples = np.frombuffer(pcm, dtype="<i2")
    if channels == 2:
        samples = samples.reshape(-1, 2).mean(axis=1, dtype=np.float32)
    else:
        samples = samples.astype(np.float32)
    samples /= 32768
    return resample_poly(samples, WHISPER_RATE // factor, rate // factor)


def iter_capture_blocks(
    directory, speaker, start=0.0, end=None, *, block_seconds=RETRANSCRIPTION_BLOCK_SECONDS, timeline=None,
):
    """Yield ``(capture_seconds, mono16k)`` blocks for a capture-time range."""
    if timeline is None:
        timeline = read_timeline(directory)
    entries = timeline.get(speaker)
    if not entries:
        # Legacy sessions predate timeline.jsonl; WAV time is the only clock.
        yield from iter_audio_blocks(directory, speaker, start, end, block_seconds=block_seconds)
        return
    for capture, wav_low, wav_high in capture_intervals(entries, start, end):
        for wav_offset, audio in iter_audio_blocks(
            directory, speaker, wav_low, wav_high, block_seconds=block_seconds,
        ):
            yield capture + (wav_offset - wav_low), audio


@dataclass(frozen=True, slots=True)
class Retranscription:
    directory: Path
    tag: str
    segments: int


def _result_words(result):
    words = []
    for item in result or ():
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            words.append((item[0], item[1], str(item[2])))
            continue
        segment_words = getattr(item, "words", None)
        if segment_words:
            words.extend((word.start, word.end, word.word) for word in segment_words)
            continue
        text = getattr(item, "text", None)
        if text:
            words.append((getattr(item, "start", 0.0), getattr(item, "end", 0.0), text))
    return words


def _transcribe_block(asr, audio, language):
    previous_language = getattr(asr, "original_language", None)
    asr.original_language = None if language == "auto" else language
    try:
        return asr.transcribe(audio)
    finally:
        asr.original_language = previous_language


def _transcribe_speakers(transcribe, directory, speakers, timeline, start, end):
    collected = {}
    for speaker in speakers:
        words = []
        for offset, audio in iter_capture_blocks(directory, speaker, start, end, timeline=timeline):
            if not np.any(audio) or not get_speech_timestamps(audio):
                continue
            for begin, finish, text in _result_words(transcribe(audio)):
                if begin is None or finish is None:
                    continue
                words.append((offset + float(begin), offset + float(finish), text))
        collected[speaker] = group_words(sorted(words, key=lambda word: word[0]))
    return collected


def validate_retranscription(session, *, speaker=None, start=0.0, end=None, timeline=None):
    """Validate an archived session and return ``(speakers, duration, end)``."""
    directory = Path(session.directory)
    available = list_speakers(directory)
    if speaker is not None and speaker not in available:
        raise ValueError(f"No WAV track found for speaker `{speaker}` in this session.")
    speakers = [speaker] if speaker is not None else available
    if not speakers:
        raise ValueError("This session has no speaker WAV tracks to retranscribe.")
    if start < 0:
        raise ValueError("--from cannot be negative.")
    if end is not None and end <= start:
        raise ValueError("--to must be later than --from.")
    if timeline is None:
        timeline = read_timeline(directory)
    if any(timeline.get(user_id) for user_id in speakers):
        duration = capture_duration(directory, speakers, timeline=timeline)
    else:
        duration = max(audio_duration(directory, user_id) for user_id in speakers)
    if start >= duration:
        raise ValueError(f"--from is past the end of this session ({format_timestamp(duration)}).")
    if end is not None and end > duration:
        end = duration
    return speakers, duration, end


def retranscribe_session(session, *, model, language="auto", speaker=None, start=0.0, end=None):
    """Transcribe archived speaker WAVs into a timestamped variant directory."""
    directory = Path(session.directory)
    names = read_speakers(directory)
    timeline = read_timeline(directory)
    speakers, duration, end = validate_retranscription(
        session, speaker=speaker, start=start, end=end, timeline=timeline,
    )

    from .transcription import get_stream_pool  # Loaded after this module during import.

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    range_label = f"{start:.0f}-{duration if end is None else end:.0f}"
    raw_tag = f"{stamp}-{model}-{language}-{f's{speaker}' if speaker is not None else 'all'}-{range_label}"
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_tag).strip("-")[:120]
    root = directory / RETRANSCRIPTIONS
    root.mkdir(parents=True, exist_ok=True)
    # Build in a hidden temporary directory and rename only after a complete
    # run, so a failed transcription cannot leave a half-written variant.
    work = Path(tempfile.mkdtemp(prefix=f".{tag}-", dir=root))
    try:
        request = {
            "model": model,
            "language": language,
            "speaker": speaker,
            "from": start,
            "to": end,
            "created": datetime.now(UTC).isoformat(),
        }
        (work / "request.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
        write_speakers(work, names)
        with (work / MARKERS_FILE).open("w", encoding="utf-8") as file:
            for marker in iter_markers(directory):
                file.write(json.dumps(marker, ensure_ascii=False) + "\n")
            marker = {"time": start, "kind": "retranscription", "label": f"{model} · {language}"}
            file.write(json.dumps(marker, ensure_ascii=False) + "\n")

        pool = get_stream_pool()

        def transcribe(audio):
            return pool.run(model, _transcribe_block, audio, language)

        try:
            collected = _transcribe_speakers(
                transcribe, directory, speakers, timeline, start, end,
            )
        finally:
            evict = getattr(pool, "evict", None)
            if evict is not None and model != config.settings.whisper_model:
                evict(model)
        segments = 0
        lines = []
        with (work / SEGMENTS_FILE).open("w", encoding="utf-8") as file:
            for user_id in speakers:
                name = names.get(user_id, "User")
                for group in collected[user_id]:
                    record = {
                        "start": group["start"],
                        "end": group["end"],
                        "speaker": user_id,
                        "name": name,
                        "text": group["text"],
                        "source": "retranscription",
                    }
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    lines.append(f"[{format_timestamp(group['start'])}] {name} ({user_id}): {group['text']}")
                    segments += 1
        (work / "transcript.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        suffix = 1
        while True:
            variant = root / (tag if suffix == 1 else f"{tag}-{suffix}")
            suffix += 1
            if variant.exists():
                continue
            try:
                work.rename(variant)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
            else:
                break
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return Retranscription(variant, variant.name, segments)


def parse_retranscribe(args, default_model):
    class _Parser(argparse.ArgumentParser):
        def error(self, message):
            raise ValueError(message)

    parser = _Parser(add_help=False, allow_abbrev=False)

    def positive_id(value):
        if not re.fullmatch(r"[0-9]{1,20}", value) or int(value) == 0:
            raise ValueError("expected a positive Discord ID")
        return int(value)

    parser.add_argument("session", nargs="?")
    parser.add_argument("--model", default=default_model)
    parser.add_argument("--language", default="auto")
    parser.add_argument("--speaker", type=positive_id)
    parser.add_argument("--from", dest="start", type=parse_offset, default=0.0)
    parser.add_argument("--to", dest="end", type=parse_offset)
    try:
        options = vars(parser.parse_args(args))
    except ValueError:
        raise ValueError("Use `retranscribe [session ID] [--model M] [--language L] "
                         "[--speaker ID] [--from TIME] [--to TIME]`.") from None
    if options["start"] < 0:
        raise ValueError("--from cannot be negative.")
    if options["end"] is not None and options["end"] <= options["start"]:
        raise ValueError("--to must be later than --from.")
    return options

