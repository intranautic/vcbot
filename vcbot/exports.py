"""Timestamped session metadata, markers, and transcript exports."""

import argparse
import json
import math
import re
import wave
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from faster_whisper.vad import get_speech_timestamps
from scipy.signal import resample_poly

SEGMENTS_FILE = "segments.jsonl"
MARKERS_FILE = "markers.jsonl"
SPEAKERS_FILE = "speakers.json"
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


def _read_jsonl(path):
    path = Path(path)
    records = []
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
                    records.append(record)
    except FileNotFoundError:
        return []
    return records


def read_segments(directory):
    return _read_jsonl(Path(directory) / SEGMENTS_FILE)


def read_markers(directory):
    return _read_jsonl(Path(directory) / MARKERS_FILE)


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
    path = Path(directory) / SPEAKERS_FILE
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({str(key): value for key, value in names.items()}, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(path)


def format_timestamp(seconds):
    """Format a capture-relative offset as ``HH:MM:SS``."""
    seconds = max(0.0, float(seconds))
    hours, remainder = divmod(int(seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _cue_time(seconds, separator):
    milliseconds = max(0, round(float(seconds) * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{milliseconds:03d}"


def _cue_text(text):
    return " ".join(str(text).split())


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
        try:
            start = max(0.0, float(segment["start"]))
            end = max(start, float(segment.get("end", start)))
        except (KeyError, TypeError, ValueError):
            continue
        text = _cue_text(segment.get("text") or "")
        if not text:
            continue
        speaker = _cue_text(segment.get("name") or segment.get("speaker") or "")
        cues.append((start, max(end, start + 0.2), f"{speaker}: {text}" if speaker else text))
    for marker in markers:
        try:
            when = max(0.0, float(marker["time"]))
        except (KeyError, TypeError, ValueError):
            continue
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
    if fmt == "json":
        payload = {
            "session": session_id or directory.name,
            "segments": [
                {
                    "start": max(0.0, float(segment.get("start", 0.0))),
                    "end": max(0.0, float(segment.get("end", segment.get("start", 0.0)))),
                    "speaker": segment.get("speaker"),
                    "name": segment.get("name"),
                    "text": segment.get("text", ""),
                }
                for segment in segments
            ],
            "markers": markers,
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
    path.write_text(text, encoding="utf-8")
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
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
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
    buffers = []
    buffered = 0
    block_start = None
    position = 0
    for path in paths:
        with wave.open(str(path), "rb") as wav:
            while True:
                data = wav.readframes(block_frames)
                if not data:
                    break
                count = len(data) // (2 * channels)
                lo = max(position, first)
                hi = position + count if last is None else min(position + count, last)
                if hi > lo:
                    begin = (lo - position) * 2 * channels
                    finish = (hi - position) * 2 * channels
                    if block_start is None:
                        block_start = lo
                    buffers.append(data[begin:finish])
                    buffered += hi - lo
                position += count
                if last is not None and position >= last:
                    break
                if buffered >= block_frames:
                    samples = np.frombuffer(b"".join(buffers), dtype="<i2")
                    if channels == 2:
                        samples = samples.reshape(-1, 2).mean(axis=1, dtype=np.float32)
                    else:
                        samples = samples.astype(np.float32)
                    mono = samples / 32768
                    factor = math.gcd(WHISPER_RATE, rate)
                    audio = resample_poly(mono, WHISPER_RATE // factor, rate // factor)
                    yield block_start / rate, audio.astype(np.float32)
                    buffers = []
                    buffered = 0
                    block_start = None
    if buffered:
        samples = np.frombuffer(b"".join(buffers), dtype="<i2")
        if channels == 2:
            samples = samples.reshape(-1, 2).mean(axis=1, dtype=np.float32)
        else:
            samples = samples.astype(np.float32)
        mono = samples / 32768
        factor = math.gcd(WHISPER_RATE, rate)
        audio = resample_poly(mono, WHISPER_RATE // factor, rate // factor)
        yield block_start / rate, audio.astype(np.float32)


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


def _transcribe_speakers(asr, directory, speakers, names, language, start, end):
    previous_language = getattr(asr, "original_language", None)
    asr.original_language = None if language == "auto" else language
    collected = {}
    try:
        for speaker in speakers:
            words = []
            for offset, audio in iter_audio_blocks(directory, speaker, start, end):
                if not np.any(audio) or not get_speech_timestamps(audio):
                    continue
                for begin, finish, text in _result_words(asr.transcribe(audio)):
                    if begin is None or finish is None:
                        continue
                    words.append((offset + float(begin), offset + float(finish), text))
            collected[speaker] = group_words(sorted(words, key=lambda word: word[0]))
    finally:
        asr.original_language = previous_language
    return collected


def retranscribe_session(session, *, model, language="auto", speaker=None, start=0.0, end=None):
    """Transcribe archived speaker WAVs into a timestamped variant directory."""
    directory = Path(session.directory)
    names = read_speakers(directory)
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
    duration = max(audio_duration(directory, user_id) for user_id in speakers)
    if start >= duration:
        raise ValueError(f"--from is past the end of this session ({format_timestamp(duration)}).")
    if end is not None and end > duration:
        end = duration

    from .transcription import get_stream_pool  # Loaded after this module during import.

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    range_label = f"{start:.0f}-{duration if end is None else end:.0f}"
    raw_tag = f"{stamp}-{model}-{language}-{f's{speaker}' if speaker is not None else 'all'}-{range_label}"
    tag = re.sub(r"[^A-Za-z0-9._-]+", "-", raw_tag).strip("-")[:120]
    root = directory / RETRANSCRIPTIONS
    root.mkdir(parents=True, exist_ok=True)
    variant = root / tag
    suffix = 2
    while variant.exists():
        variant = root / f"{tag}-{suffix}"
        suffix += 1
    variant.mkdir()

    request = {
        "model": model,
        "language": language,
        "speaker": speaker,
        "from": start,
        "to": end,
        "created": datetime.now(UTC).isoformat(),
    }
    (variant / "request.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    write_speakers(variant, names)
    markers = read_markers(directory)
    markers.append({"time": start, "kind": "retranscription", "label": f"{model} · {language}"})
    with (variant / MARKERS_FILE).open("w", encoding="utf-8") as file:
        for marker in markers:
            file.write(json.dumps(marker, ensure_ascii=False) + "\n")

    collected = get_stream_pool().run(
        model, _transcribe_speakers, directory, speakers, names, language, start, end,
    )
    segments = 0
    lines = []
    with (variant / SEGMENTS_FILE).open("w", encoding="utf-8") as file:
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
    (variant / "transcript.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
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

