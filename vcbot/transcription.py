"""Receive Discord voice with discord.py-self 2.1 and transcribe locally."""

import asyncio
import logging
import os
import struct
import tempfile
import threading
import wave
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from queue import Full, Queue
from time import perf_counter
from typing import BinaryIO
from weakref import WeakValueDictionary

import davey
import discord
import numpy as np
from discord.voice_state import VoiceConnectionState
from faster_whisper.vad import get_speech_timestamps
from nacl.exceptions import CryptoError
from nacl.secret import Aead
from scipy.signal import resample_poly

from . import config
from .archive import AUDIO_ONLY_MARKER, find_session, write_status
from .exports import (
    MARKERS_FILE,
    SEGMENTS_FILE,
    TIMELINE_FILE,
    JsonlLog,
    format_timestamp,
    write_speakers,
)
from .whisper_backend import (
    ROCM_BATCH_SIZE,
    ROCM_DEVICE,
    StreamingTranscriber,
    WhisperBackendError,
    available_models,
    gpu_memory_budget,
    model_vram_bytes,
    whisper_load,
)

log = logging.getLogger(__name__)
PCM_BYTES_PER_SECOND = 48000 * 2 * 2  # 48 kHz, stereo, signed 16-bit
RTP_RESYNC_SECONDS = 5.0
# Discord sends 20 ms Opus frames. Hold a few packets briefly so ordinary
# network reordering is decoded in sequence without adding audible latency.
RTP_JITTER_FRAMES = 4
RTP_JITTER_SECONDS = 0.08
# Coalesce socket-thread wakeups during bursts without waiting for a batch to fill.
RTP_DISPATCH_BATCH = 16
RTP_DISPATCH_BACKLOG = 512  # Keep memory bounded when the event loop falls behind.
RTP_SPEAKER_WAIT_SECONDS = 0.12
RTP_SPEAKER_BACKLOG = 64
GAP_MARKER_PACKETS = 8  # Smaller losses stay in counters and out of the timeline.
GAP_COALESCE_SECONDS = 1.5  # Merge nearby losses from the same speaker into one marker.
UDP_KEEPALIVE_SECONDS = 5.0
PAUSE_CHECK_SECONDS = 0.25
RTP_NONCE_SUFFIX = bytes(20)
RECORDING_GAIN_DB = -6.0
RECORDING_GAIN = 10 ** (RECORDING_GAIN_DB / 20)
# Keep the silence gate sensitive to the same input levels after decoder gain.
SILENCE_RMS = 0.002 * RECORDING_GAIN
SILENCE_PEAK = 0.01 * RECORDING_GAIN
ANALYSIS_FRAME_SAMPLES = 320  # 20 ms at Whisper's 16 kHz input rate.
MIN_AUDIBLE_FRAMES = 3
# Hold at most this much audio per speaker while its previous chunk is still
# queued or being transcribed, so backpressure cannot grow without bound.
MAX_HOLD_BYTES = 30 * PCM_BYTES_PER_SECOND
MAX_PUSH_BYTES = 8 * PCM_BYTES_PER_SECOND
MAX_WAV_BACKLOG_BYTES = 32 * 1024 * 1024
MAX_WAV_PART_BYTES = (1 << 32) - 64  # Leave room for RIFF headers; align to a stereo frame.
# Batch archive writes through a buffered file so voice capture does not pay for
# one syscall per decoded chunk. Blocks stay frame-aligned because WAV samples
# are 16-bit stereo.
WAV_WRITE_BUFFER_BYTES = 1 << 20
WAV_WRITE_BLOCK_BYTES = 1 << 20
WAV_FRAME_BYTES = 2 * 2
LEVEL_WINDOW = 5.0
LEVEL_PACKET_SECONDS = 0.02
# Retain only a short PCM ring for VAD; the rolling peak is computed
# incrementally so `>levels` does not hold five seconds of audio per speaker.
LEVEL_RING_SECONDS = 1.0
LEVEL_RING_PACKETS = round(LEVEL_RING_SECONDS / LEVEL_PACKET_SECONDS)
LEVEL_BUCKET_SECONDS = 0.5
LEVEL_BUCKET_COUNT = round(LEVEL_WINDOW / LEVEL_BUCKET_SECONDS) + 1


def stream_limit(budget):
    if budget and budget.device == ROCM_DEVICE:
        return config.settings.whisper_streams or 1
    return config.settings.whisper_streams or (4 if budget else 2)


def _log_finalize_error(task):
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log.error("Recording finalization failed", exc_info=error)


_executor = None
_stream_pool = None
_io_executor = None
_resources_lock = threading.Lock()
_wav_backlog_lock = threading.Lock()
_wav_backlog_bytes = 0
_transcript_echo = None
_finalizing_recordings = set()
_open_recordings = WeakValueDictionary()


async def wait_for_recordings():
    if _finalizing_recordings:
        await asyncio.gather(*(asyncio.shield(task) for task in _finalizing_recordings), return_exceptions=True)


async def session_status(session):
    if session.status != "active":
        return session.status
    recording = _open_recordings.get(session.directory)
    if recording is not None:
        return "finalizing" if recording.closing else "active"
    # Finalization may have completed after the archive scan read the marker.
    latest = await asyncio.to_thread(find_session, session.directory.parent, session.directory.name)
    return latest.status if latest is not None and latest.status != "active" else "interrupted"


def get_stream_pool():
    global _stream_pool
    with _resources_lock:
        if _stream_pool is None:
            budget = gpu_memory_budget()
            _stream_pool = StreamPool(stream_limit(budget), budget)
        return _stream_pool


def get_executor():
    """Shared thread pool so several streams can run Whisper at once."""
    global _executor
    with _resources_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=config.worker_count(), thread_name_prefix="whisper"
            )
        return _executor


def get_io_executor():
    """One ordered writer for WAV and transcript files.

    A single worker keeps writes in submission order per track while moving the
    blocking file I/O off the event loop that also decodes voice packets.
    """
    global _io_executor
    with _resources_lock:
        if _io_executor is None:
            _io_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="recording-io"
            )
        return _io_executor


def _echo_transcripts(lines):
    while True:
        line = lines.get()
        try:
            print(line, flush=True)
        except (OSError, UnicodeError, ValueError):
            continue


def _queue_transcript_echo(line):
    global _transcript_echo
    with _resources_lock:
        if _transcript_echo is None:
            _transcript_echo = Queue(maxsize=128)
            threading.Thread(
                target=_echo_transcripts, args=(_transcript_echo,), name="transcript-echo", daemon=True,
            ).start()
    try:
        _transcript_echo.put_nowait(line)
    except Full:
        pass  # Echo is best-effort and must never stall recording.


@dataclass(slots=True)
class WavTrack:
    writer: wave.Wave_write | None = None
    file: BinaryIO | None = None
    part: int = 1
    size: int = 0
    failed: bool = False


@dataclass(slots=True)
class _PooledModel:
    name: str
    model: object
    idle_since: float


class StreamPool:
    """Cap Whisper instances across all models and recordings in this process."""

    def __init__(self, max_streams, budget=None):
        self.max_streams = max_streams
        self.budget = budget
        self.device = budget.device if budget else "cpu"
        self._available = []
        # Includes idle models, checked-out models, and loads in progress.
        self._count = 0
        self._estimated_vram = 0
        self._cond = threading.Condition()

    def _acquire(self, name):
        needed = model_vram_bytes(name, self.device) if self.budget else 0
        with self._cond:
            while True:
                matching = next((i for i, entry in enumerate(self._available) if entry.name == name), None)
                estimated = self._estimated_vram + (needed if matching is None else 0)
                has_slot = matching is not None or self._count < self.max_streams
                if has_slot and (self.budget is None or self.budget.allows(estimated)):
                    if matching is not None:
                        return self._available.pop(matching).model
                    self._count += 1
                    self._estimated_vram = estimated
                    break

                # Drop the oldest idle model, preserving one matching instance
                # when possible. Never evict a model during load or inference.
                evict = 1 if matching == 0 and len(self._available) > 1 else 0
                if evict < len(self._available):
                    if self.budget:
                        self._estimated_vram -= model_vram_bytes(self._available[evict].name, self.device)
                    del self._available[evict]
                    self._count -= 1
                    self._cond.notify_all()
                elif self._count > len(self._available):
                    self._cond.wait()
                else:
                    raise self.budget.error(name)
        try:
            model = whisper_load(name, self.device)
            with self._cond:
                if self.budget and not self.budget.allows(self._estimated_vram):
                    del model
                    raise self.budget.error(name)
            return model
        except BaseException:
            with self._cond:
                self._count -= 1
                self._estimated_vram -= needed
                self._cond.notify_all()
            raise

    def run(self, name, operation, *args):
        model = self._acquire(name)
        try:
            return operation(model, *args)
        finally:
            with self._cond:
                self._available.append(_PooledModel(name, model, perf_counter()))
                del model
                self._cond.notify_all()

    def evict(self, name=None):
        """Drop idle models, optionally only `name`, and return how many."""
        dropped = 0
        with self._cond:
            kept = []
            for entry in self._available:
                if name is not None and entry.name != name:
                    kept.append(entry)
                    continue
                if self.budget:
                    self._estimated_vram -= model_vram_bytes(entry.name, self.device)
                self._count -= 1
                dropped += 1
            self._available = kept
            if dropped:
                self._cond.notify_all()
        return dropped

    def evict_idle(self, seconds, now=None):
        """Drop models unused for at least `seconds`, preserving active ones."""
        if seconds is None or seconds <= 0:
            return 0
        now = perf_counter() if now is None else now
        dropped = 0
        with self._cond:
            kept = []
            for entry in self._available:
                if now - entry.idle_since < seconds:
                    kept.append(entry)
                    continue
                if self.budget:
                    self._estimated_vram -= model_vram_bytes(entry.name, self.device)
                self._count -= 1
                dropped += 1
            self._available = kept
            if dropped:
                self._cond.notify_all()
        return dropped


class UnknownWhisperModel(ValueError):
    pass


def recording_models():
    try:
        return available_models(get_stream_pool().device)
    except WhisperBackendError:
        # Model names remain useful even if the configured GPU is unavailable.
        return available_models()


def prepare_model(name):
    choices = available_models()
    if name not in choices:
        raise UnknownWhisperModel(f"Unknown Whisper model. Choose one of: {', '.join(choices)}.")
    pool = get_stream_pool()
    choices = available_models(pool.device)
    if name not in choices:
        raise UnknownWhisperModel(
            f"Whisper `{name}` is unavailable on `{pool.device}`. Choose one of: {', '.join(choices)}."
        )
    return pool.run(name, lambda _: pool.device)


def prepare_speech(pcm, *, keep_quiet=False):
    """Resample PCM, retaining quiet chunks when the streaming VAD needs them."""
    if not pcm:
        return None
    frames = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2)
    mono = frames.mean(axis=1, dtype=np.float32) / 32768
    audio = resample_poly(mono, 1, 3)  # Low-pass before converting 48 kHz to 16 kHz.
    peak = np.max(np.abs(audio))
    if peak < SILENCE_PEAK:
        return audio if keep_quiet else None
    complete = audio.size // ANALYSIS_FRAME_SAMPLES * ANALYSIS_FRAME_SAMPLES
    windows = audio[:complete].reshape(-1, ANALYSIS_FRAME_SAMPLES)
    energy = np.einsum("ij,ij->i", windows, windows)
    if np.count_nonzero(energy >= ANALYSIS_FRAME_SAMPLES * SILENCE_RMS**2) < MIN_AUDIBLE_FRAMES:
        return audio if keep_quiet else None
    if peak < 0.1:
        audio *= min(4.0, 0.1 / peak)
    return audio


def transcript_tail(channel_id, count, path=None):
    if path is None:
        candidates = config.settings.recordings_dir.glob(f"*-{channel_id}-*/transcript.txt")
        path = max(candidates, key=lambda p: (p.parent.name.split("-", 1)[0], p.stat().st_mtime_ns),
                   default=None)
        if path is None:
            return None
    if count <= 0:
        return ""
    with path.open("rb") as transcript:
        position = transcript.seek(0, os.SEEK_END)
        chunks = []
        newlines = 0
        # Include the delimiter before the first requested line, even if the
        # file ends with a newline. Decode only complete lines after joining.
        while position and newlines <= count:
            size = min(position, 8192)
            position -= size
            transcript.seek(position)
            chunk = transcript.read(size)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
    lines = b"".join(reversed(chunks)).split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    tail = b"\n".join(lines[-count:]).decode("utf-8")
    return tail.replace("\r\n", "\n").rstrip("\r\n")


def _recording_decoder():
    decoder = discord.opus.Decoder()
    # Apply headroom inside Opus, before quantizing to signed 16-bit samples.
    decoder.set_gain(RECORDING_GAIN_DB)
    return decoder


@dataclass(slots=True)
class Speaker:
    user_id: int
    decoder: discord.opus.Decoder | None = None
    pcm: bytearray = field(default_factory=bytearray)
    last_audio: float = 0
    sequence: int | None = None
    highest_sequence: int | None = None
    jitter: dict[int, tuple[int, bytes, float]] = field(default_factory=dict)
    jitter_timer: asyncio.TimerHandle | None = None
    streaming: bool = False
    buffer_started: float | None = None
    push_bytes: int = 0
    recent_audio: deque = field(default_factory=lambda: deque(maxlen=LEVEL_RING_PACKETS))
    level_buckets: deque = field(default_factory=lambda: deque(maxlen=LEVEL_BUCKET_COUNT))
    level_at: float | None = None


@dataclass(frozen=True, slots=True)
class LevelWindow:
    peak: float
    updated_at: float | None
    packets: tuple[tuple[float, bytes], ...]


class RecordingUnavailable(RuntimeError):
    """The local system cannot decode Discord voice at all."""


@dataclass(slots=True)
class SpeechChunk:
    user_id: int
    pcm: bytearray
    endpoint: bool
    captured_at: float | None = None
    queued_at: float | None = None
    timings: dict[str, float] = field(default_factory=dict)


LATENCY_STAGES = {
    "buffering": "PCM buffer", "queue": "queue", "vad": "VAD",
    "model_wait": "model wait", "whisper": "Whisper", "confirmation": "confirmation work",
    "text_ready": "chunk to text ready",
}


def input_level(packets, vad):
    """Measure the decoder output and optionally check it for speech."""
    samples = np.frombuffer(b"".join(packets), dtype="<i2")
    if not samples.size:
        return 0.0, False
    peak = max(int(samples.max()), -int(samples.min())) / 32768
    speech = False
    if vad and peak:
        mono = samples.reshape(-1, 2).mean(axis=1, dtype=np.float32) / 32768
        speech = bool(get_speech_timestamps(resample_poly(mono, 1, 3)))
    return peak, speech


class Recording:
    """Own one session's files and inference queue until its last chunk is written."""

    COALESCE_AFTER = 16
    MAX_PENDING = 32
    MAX_QUEUED_BYTES = 60 * PCM_BYTES_PER_SECOND  # Across all speakers in this call.
    # Whisper pads every input to its 30 s window, so one large push costs about
    # the same as several small ones. While backlogged, coalesce up to that window.
    MAX_CHUNK_BYTES = 30 * PCM_BYTES_PER_SECOND

    def __init__(self, channel, model_name, language=None, vad=None):
        self.audio_only = model_name is None
        self.streams = None if self.audio_only else get_stream_pool()
        self.model_name = model_name
        self.language = config.normalize_whisper_language(
            config.settings.whisper_language if language is None else language
        )
        self.vad = not self.audio_only and (config.settings.whisper_vad if vad is None else vad)
        self.parallelism = min(self.streams.max_streams, config.worker_count()) if self.streams else 0
        self.channel_id = channel.id
        recordings_dir = config.settings.recordings_dir
        buffer_seconds = config.settings.whisper_buffer_seconds
        if buffer_seconds is None:
            buffer_seconds = config.settings.whisper_chunk_seconds
        self.chunk_bytes = max(
            1, min(self.MAX_CHUNK_BYTES, round(buffer_seconds * PCM_BYTES_PER_SECOND))
        )
        self.push_ratio = max(1.0, config.settings.whisper_push_ratio)
        self.max_push_bytes = max(self.chunk_bytes, MAX_PUSH_BYTES)
        self.pause_seconds = config.settings.whisper_pause_seconds
        recordings_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.directory = Path(tempfile.mkdtemp(dir=recordings_dir, prefix=f"{stamp}-{channel.id}-"))
        self.transcript_path = None if self.audio_only else self.directory / "transcript.txt"
        self.segments_path = None if self.audio_only else self.directory / SEGMENTS_FILE
        self.markers_path = self.directory / MARKERS_FILE
        self.speaker_names = {}
        write_status(self.directory, "active")
        if self.audio_only:
            (self.directory / AUDIO_ONLY_MARKER).touch(exist_ok=False)
        self.transcript = self.transcript_path.open("x", encoding="utf-8") if self.transcript_path else None
        self.segments_log = JsonlLog(self.segments_path) if self.segments_path is not None else None
        self.markers_log = JsonlLog(self.markers_path)
        self.timeline_log = JsonlLog(self.directory / TIMELINE_FILE)
        self.pending_writes = set()
        self.io = get_io_executor()
        self.tracks = {}  # Owned by the writer thread only.
        self.pending = deque()
        self.inflight = {}  # user_id -> transcription future; one per stream keeps lines ordered
        self.inflight_chunks = {}
        self.queued_bytes = 0
        self.work_ready = asyncio.Event()
        self.on_stream_available = None
        self.transcript_changed = asyncio.Event()
        self.transcript_finished = False
        self.closing = False
        self._finish_task = None
        self.speaker_streams = {}
        self.audio_error = None
        self.transcript_error = None
        self.marker_error = None
        self.echo_transcript = True
        self.rtp_received = 0
        self.rtp_decoded = 0
        self.rtp_errors = 0
        self.rtp_lost = 0
        self.rtp_late = 0
        self.rtp_reordered = 0
        self.rtp_duplicates = 0
        self.rtp_dispatch_dropped = 0
        self.last_decoded_at = None
        self.transcript_lines = 0
        self.transcription_errors = 0
        self.dropped_bytes = 0
        self.wav_only_bytes = 0
        self.wav_backlog_bytes = 0
        self.wav_dropped_bytes = 0
        self.vad_skipped_chunks = 0
        self.latency = {stage: deque(maxlen=256) for stage in LATENCY_STAGES}
        self.first_audio_at = None
        self.first_text_latency = None
        self.pending_gaps = {}  # user_id -> {at, last, packets}; loop-owned.
        self.gap_timers = {}
        self.gap_history = deque(maxlen=16)
        self.started_at = asyncio.get_running_loop().time()
        self.excluded = set()
        self.resumed_at = {}
        self.worker = None if self.audio_only else asyncio.create_task(self._write_transcripts(channel))
        _open_recordings[self.directory] = self
        self.add_marker("recording-start")

    def _packet_summary(self, speakers=None):
        lost = self.rtp_lost
        total = lost + self.rtp_decoded
        loss = 100 * lost / total if total else 0.0
        summary = (
            f"**Voice packets:** {self.rtp_received} received · {self.rtp_decoded} decoded · "
            f"{self.rtp_errors} decode errors · {self.rtp_reordered} reordered · "
            f"{lost} lost ({loss:.1f}%) · {self.rtp_late} late · "
            f"{self.rtp_duplicates} duplicates · {self.rtp_dispatch_dropped} dropped from receive queue"
        )
        if speakers is not None:
            summary += f" · {sum(len(speaker.jitter) for speaker in speakers)} held in jitter"
        if self.last_decoded_at is not None:
            age = asyncio.get_running_loop().time() - self.last_decoded_at
            summary += f" · last decoded {age:.1f}s ago"
        else:
            summary += " · last decoded none yet"
        return summary

    def diagnostics(self):
        packets = self._packet_summary()
        if self.audio_only:
            return [
                "**Recording:** audio only · Whisper disabled",
                packets,
                f"**WAV writes:** {'error' if self.audio_error else 'no errors'}",
            ]
        return [
            f"**Recording:** `{self.model_name}` (`{self.language}`) on `{self.streams.device}` · "
            f"VAD {'on' if self.vad else 'off'} · "
            f"Whisper limit {self.streams.max_streams} · queued chunks {len(self.pending)} "
            f"({self.queued_bytes / PCM_BYTES_PER_SECOND:.1f}s of audio)",
            packets,
            f"**Transcription:** {self.transcript_lines} lines written · {self.transcription_errors} errors · "
            f"{self.dropped_bytes / PCM_BYTES_PER_SECOND:.1f}s skipped under load",
            f"**WAV writes:** {'error' if self.audio_error else 'no errors'}",
            f"**Transcript writes:** {'error' if self.transcript_error else 'no errors'}",
        ]

    def set_vad(self, enabled):
        """Apply a VAD toggle to open speaker streams as well as later chunks."""
        self.vad = bool(enabled)
        for stream in self.speaker_streams.values():
            stream.vad = self.vad
        return self.vad

    def elapsed(self, now=None):
        if now is None:
            now = asyncio.get_running_loop().time()
        return max(0.0, now - self.started_at)

    def add_marker(self, kind, label=None, *, at=None, user_id=None, packets=None):
        """Append a capture-relative timeline marker without blocking capture."""
        record = {"time": self.elapsed(at), "kind": str(kind)}
        if label:
            record["label"] = str(label)
        if user_id is not None:
            record["speaker"] = int(user_id)
        if packets is not None:
            record["packets"] = int(packets)
        self.io.submit(self._append_marker, record)
        return record

    def _append_marker(self, record):
        try:
            self.markers_log.append(record)
        except OSError as error:
            if self.marker_error is None:
                self.marker_error = error
            log.warning("Could not save recording marker", exc_info=error)

    def report_gap(self, user_id, packets, at=None):
        """Coalesce nearby packet losses for one speaker into a single marker."""
        packets = int(packets)
        if packets <= 0:
            return None
        now = asyncio.get_running_loop().time() if at is None else at
        entry = self.pending_gaps.get(user_id)
        if entry is not None and now - entry["at"] <= GAP_COALESCE_SECONDS:
            entry["packets"] += packets
            entry["last"] = max(entry["last"], now)
            return entry
        self._flush_gap(user_id)
        entry = self.pending_gaps[user_id] = {"at": now, "last": now, "packets": packets}
        delay = max(0.0, now + GAP_COALESCE_SECONDS - asyncio.get_running_loop().time())
        self.gap_timers[user_id] = asyncio.get_running_loop().call_later(
            delay, self._flush_gap, user_id
        )
        return entry

    def _flush_gap(self, user_id):
        entry = self.pending_gaps.pop(user_id, None)
        timer = self.gap_timers.pop(user_id, None)
        if timer is not None:
            timer.cancel()
        if entry is None:
            return None
        record = self.add_marker(
            "gap", f"{entry['packets']} packet(s) missing", at=entry["at"],
            user_id=user_id, packets=entry["packets"],
        )
        self.gap_history.append({
            "time": record["time"], "speaker": int(user_id), "packets": entry["packets"],
        })
        return record

    def flush_gaps(self):
        for user_id in list(self.pending_gaps):
            self._flush_gap(user_id)

    def mark(self, label):
        label = " ".join(str(label).split())[:200]
        if not label:
            raise ValueError("Add a label after the command, for example `mark intro`.")
        return self.add_marker("mark", label)

    def health(self, speakers, now):
        summary = f"**Recording:** `{self.directory.name}` · {now - self.started_at:.1f}s elapsed"
        packets = self._packet_summary(speakers)
        wav_backlog = (
            f"**WAV backlog:** {self.wav_backlog_bytes / PCM_BYTES_PER_SECOND:.1f}s queued · "
            f"{self.wav_dropped_bytes / PCM_BYTES_PER_SECOND:.1f}s dropped"
        )
        if self.audio_only:
            lines = [
                f"{summary} · audio only",
                packets,
                f"**WAV writes:** {self.wav_only_bytes / PCM_BYTES_PER_SECOND:.1f}s saved · "
                f"{'error' if self.audio_error else 'OK'}",
                wav_backlog,
            ]
        else:
            buffered = [speaker for speaker in speakers if speaker.pcm]
            work = [chunk for chunk in (*self.pending, *self.inflight_chunks.values()) if chunk.pcm]
            starts = [chunk.captured_at for chunk in work] + [speaker.buffer_started for speaker in buffered]
            oldest = min((stamp for stamp in starts if stamp is not None), default=now)
            waiting_bytes = self.queued_bytes + sum(len(speaker.pcm) for speaker in buffered)
            lines = [
                summary,
                packets,
                f"**Transcription:** oldest unfinished audio {max(0, now - oldest):.1f}s old · "
                f"{waiting_bytes / PCM_BYTES_PER_SECOND:.1f}s awaiting inference · "
                f"{len(self.inflight_chunks)} chunks in flight · {self.transcription_errors} errors",
                f"**Skipped under load:** {self.dropped_bytes / PCM_BYTES_PER_SECOND:.1f}s · "
                f"{self.wav_only_bytes / PCM_BYTES_PER_SECOND:.1f}s written to WAV",
                f"**Writes:** WAV {'error' if self.audio_error else 'OK'} · "
                f"transcript {'error' if self.transcript_error else 'OK'}",
                wav_backlog,
            ]
        if self.gap_history:
            recent = list(self.gap_history)[-5:]
            timeline = " · ".join(
                f"{format_timestamp(entry['time'])} user {entry['speaker']} "
                f"({entry['packets']} packet(s))"
                for entry in recent
            )
            lines.append(f"**Gap timeline:** {timeline}")
        if self.pending_gaps:
            lines.append(f"**Pending gaps:** {len(self.pending_gaps)} speaker(s) awaiting coalescing")
        stages = []
        for stage, samples in self.latency.items():
            if samples:
                ordered = sorted(samples)
                p95 = ordered[(95 * len(ordered) - 1) // 100]
                stages.append(f"{LATENCY_STAGES[stage]} {p95 * 1000:.0f} ms")
        if stages:
            lines.append(f"**Recent latency (p95):** {' · '.join(stages)}")
        if self.first_text_latency is not None:
            lines.append(f"**First text:** {self.first_text_latency:.2f}s after first captured audio")
        if self.vad_skipped_chunks:
            lines.append(f"**VAD chunks skipped before Whisper:** {self.vad_skipped_chunks}")
        return lines

    def save_chunk(self, user_id, pcm, *, endpoint=True, captured_at=None):
        """Archive the PCM and transfer ownership of its buffer to the queue."""
        if user_id in self.excluded:
            return
        if not pcm:
            if endpoint:
                self._queue_endpoint(user_id)
            return
        if captured_at is None:
            captured_at = asyncio.get_running_loop().time()
        if self.first_audio_at is None:
            self.first_audio_at = captured_at
        # Snapshot before inference can extend or take ownership of this buffer.
        global _wav_backlog_bytes
        size = len(pcm)
        with _wav_backlog_lock:
            archive = _wav_backlog_bytes + size <= MAX_WAV_BACKLOG_BYTES
            if archive:
                _wav_backlog_bytes += size
                self.wav_backlog_bytes += size
            else:
                self.wav_dropped_bytes += size
        try:
            queued = not self.audio_only and self._enqueue_audio(user_id, pcm, endpoint, captured_at)
            if archive:
                # When inference also owns the buffer, snapshot it for the
                # archive. Otherwise transfer the buffer without copying.
                buffered = bytes(pcm) if queued else pcm
                self.io.submit(self._archive_audio, user_id, buffered, not queued, captured_at)
        except BaseException:
            if archive:
                self._release_wav_backlog(size)
            raise

    def _release_wav_backlog(self, size):
        global _wav_backlog_bytes
        with _wav_backlog_lock:
            self.wav_backlog_bytes -= size
            _wav_backlog_bytes -= size

    def _archive_audio(self, user_id, pcm, wav_only, captured_at):
        try:
            offset = self._write_audio(user_id, pcm, wav_only)
            if offset is not None:
                try:
                    self.timeline_log.append({
                        "speaker": user_id,
                        "wav": offset / PCM_BYTES_PER_SECOND,
                        "capture": self.elapsed(captured_at),
                        "duration": len(pcm) / PCM_BYTES_PER_SECOND,
                    })
                except OSError as error:
                    log.warning("Could not save WAV timeline entry", exc_info=error)
        finally:
            self._release_wav_backlog(len(pcm))

    def _enqueue_audio(self, user_id, pcm, endpoint, captured_at):
        new_total = self.queued_bytes + len(pcm)
        if new_total <= self.MAX_QUEUED_BYTES:
            if len(self.pending) >= self.COALESCE_AFTER:
                latest = self._last_pending(user_id)
                if (latest is not None and not latest.endpoint
                        and len(latest.pcm) + len(pcm) <= self.MAX_CHUNK_BYTES):
                    latest.pcm.extend(pcm)
                    latest.endpoint = endpoint
                    self.queued_bytes = new_total
                    return True
            if len(self.pending) < self.MAX_PENDING:
                buffer = pcm if isinstance(pcm, bytearray) else bytearray(pcm)
                self.pending.append(SpeechChunk(
                    user_id, buffer, endpoint, captured_at, asyncio.get_running_loop().time(),
                ))
                self.queued_bytes = new_total
                self.work_ready.set()
                return True

        if not self.dropped_bytes:
            log.warning("Whisper queue full; skipping transcription while continuing WAV capture")
        self.dropped_bytes += len(pcm)
        # Do not join audio across a gap created by overload.
        self._queue_endpoint(user_id)
        return False

    def _last_pending(self, user_id):
        return next((chunk for chunk in reversed(self.pending) if chunk.user_id == user_id), None)

    def _queue_endpoint(self, user_id):
        latest = self._last_pending(user_id)
        if latest is not None:
            latest.endpoint = True
        elif user_id in self.speaker_streams:
            # Finalizers hold no PCM and only exist for an open stream.
            self.pending.append(SpeechChunk(user_id, bytearray(), True))
            self.work_ready.set()

    def stream_busy(self, user_id):
        """True while this speaker already has audio queued or being transcribed."""
        return user_id in self.inflight or any(
            entry.user_id == user_id for entry in self.pending
        )

    def ready_to_push(self, speaker):
        """Whether the speaker has enough retained audio for a non-final push.

        While the previous push is still queued or transcribing, grow the next
        target by ``push_ratio`` instead of adding another small chunk. Once the
        stream is free and the target is reached, flush all retained audio. The
        target resets after every push and at pause/endpoint flushes.
        """
        target = speaker.push_bytes or self.chunk_bytes
        if len(speaker.pcm) < target:
            return False
        if not self.stream_busy(speaker.user_id):
            return True
        if len(speaker.pcm) >= MAX_HOLD_BYTES:
            return True
        if self.push_ratio > 1 and speaker.push_bytes < self.max_push_bytes:
            speaker.push_bytes = min(
                self.max_push_bytes, max(target + 1, round(target * self.push_ratio))
            )
        speaker.streaming = True
        return False

    def _write_audio(self, user_id, pcm, wav_only):
        track = self.tracks.setdefault(user_id, WavTrack())
        if track.failed:
            return None
        offset = (track.part - 1) * MAX_WAV_PART_BYTES + track.size
        try:
            remaining = memoryview(pcm)
            while remaining:
                if track.size == MAX_WAV_PART_BYTES:
                    self._close_wav(track)
                    track.part += 1
                    track.size = 0
                if track.writer is None:
                    suffix = "" if track.part == 1 else f".part{track.part:04d}"
                    path = self.directory / f"{user_id}{suffix}.wav"
                    track.file = path.open("wb", buffering=WAV_WRITE_BUFFER_BYTES)
                    try:
                        track.writer = wave.open(track.file, "wb")
                        track.writer.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                    except BaseException:
                        self._close_wav(track)
                        raise
                size = min(
                    len(remaining),
                    MAX_WAV_PART_BYTES - track.size,
                    WAV_WRITE_BLOCK_BYTES,
                )
                aligned = size - size % WAV_FRAME_BYTES
                if aligned:
                    size = aligned
                track.writer.writeframes(remaining[:size])
                track.size += size
                if wav_only:
                    self.wav_only_bytes += size
                remaining = remaining[size:]
        except (OSError, ValueError, wave.Error, struct.error) as error:
            track.failed = True
            if self.audio_error is None:
                self.audio_error = error
            return None
        return offset

    @staticmethod
    def _close_wav(track):
        """Close the wave wrapper and the buffered handle it writes through."""
        writer, track.writer = track.writer, None
        file, track.file = track.file, None
        try:
            if writer is not None:
                writer.close()
        finally:
            if file is not None:
                file.close()

    def _write_line(self, line):
        try:
            self.transcript.write(line + "\n")
            self.transcript.flush()
        except (OSError, UnicodeError) as error:
            if self.transcript_error is None:
                self.transcript_error = error
        else:
            self.transcript_lines += 1
        if self.echo_transcript:
            _queue_transcript_echo(line)

    def _write_transcript(self, user_id, name, text, start, end):
        self._write_line(f"{name} ({user_id}): {text}")
        if self.segments_log is not None:
            try:
                self.segments_log.append({
                    "start": start, "end": end, "speaker": user_id, "name": name,
                    "text": text, "source": "live",
                })
            except OSError as error:
                if self.transcript_error is None:
                    self.transcript_error = error
                log.warning("Could not save timestamped transcript segment", exc_info=error)
        if name and self.speaker_names.get(user_id) != name:
            self.speaker_names[user_id] = name
            try:
                write_speakers(self.directory, self.speaker_names)
            except OSError as error:
                log.warning("Could not save speaker names", exc_info=error)

    def _submit_write(self, operation, *args):
        """Queue a transcript write without delaying the next inference dispatch."""
        future = asyncio.get_running_loop().run_in_executor(self.io, operation, *args)
        self.pending_writes.add(future)
        future.add_done_callback(self._write_done)

    def _write_done(self, future):
        self.pending_writes.discard(future)
        if future.cancelled():
            return
        error = future.exception()
        if error is not None:
            if self.transcript_error is None:
                self.transcript_error = error
            log.error("Transcript write failed", exc_info=error)
        else:
            self._notify_transcript_changed()

    def _notify_transcript_changed(self):
        # Wake every reader. Readers take the next event before reading the file
        # so a write during a read or message edit cannot be missed.
        self.transcript_changed.set()
        self.transcript_changed = asyncio.Event()

    def _close_files(self):
        for record_log in (self.segments_log, self.markers_log, self.timeline_log):
            if record_log is None:
                continue
            try:
                record_log.close()
            except OSError as error:
                if self.transcript_error is None:
                    self.transcript_error = error
        for track in self.tracks.values():
            try:
                self._close_wav(track)
            except (OSError, ValueError, wave.Error, struct.error) as error:
                if self.audio_error is None:
                    self.audio_error = error
        if self.transcript is not None:
            try:
                self.transcript.close()
            except (OSError, ValueError) as error:
                if self.transcript_error is None:
                    self.transcript_error = error

    async def _write_transcripts(self, channel):
        loop = asyncio.get_running_loop()
        executor = get_executor()
        inflight = self.inflight
        while True:
            self.work_ready.clear()
            completed = []
            for user_id, future in list(inflight.items()):
                if not future.done():
                    continue
                del inflight[user_id]
                completed.append(user_id)
                chunk = self.inflight_chunks.pop(user_id, None)
                try:
                    result = future.result()
                except Exception:
                    self.transcription_errors += 1
                    log.exception("Transcription failed for user %s", user_id)
                    continue
                if self.streams.device == ROCM_DEVICE:
                    text, error = result[user_id]
                    if error is not None:
                        self.transcription_errors += 1
                        log.error("Transcription failed for user %s", user_id, exc_info=error)
                else:
                    text = result
                if text:
                    now = loop.time()
                    if self.first_text_latency is None and self.first_audio_at is not None:
                        self.first_text_latency = now - self.first_audio_at
                    if chunk is not None and chunk.captured_at is not None:
                        chunk.timings["text_ready"] = now - chunk.captured_at
                    name = self._speaker_name(channel, user_id)
                    if chunk is not None and chunk.captured_at is not None:
                        start = max(0.0, chunk.captured_at - self.started_at)
                        finish = start + len(chunk.pcm) / PCM_BYTES_PER_SECOND
                        self._submit_write(self._write_transcript, user_id, name, text, start, finish)
                    else:
                        # Finalizers have no PCM or timestamp, so they cannot produce a segment.
                        self._submit_write(self._write_line, f"{name} ({user_id}): {text}")
                if chunk is not None:
                    self.vad_skipped_chunks += "vad" in chunk.timings and "model_wait" not in chunk.timings
                    for stage, duration in chunk.timings.items():
                        self.latency[stage].append(duration)
            if self.on_stream_available is not None and not self.closing:
                for user_id in completed:
                    if not self.stream_busy(user_id):
                        try:
                            self.on_stream_available(self, user_id)
                        except Exception:
                            log.exception("Could not retry buffered audio for user %s", user_id)
            self._dispatch(loop, executor, inflight)
            if self.closing and not self.pending and not inflight:
                return
            await self.work_ready.wait()

    @staticmethod
    def _speaker_name(channel, user_id):
        if isinstance(channel, discord.DMChannel):
            member = channel.recipient
            if member is not None and member.id != user_id:
                member = None
        elif isinstance(channel, discord.GroupChannel):
            member = discord.utils.get(channel.recipients, id=user_id)
        else:
            member = channel.guild.get_member(user_id)
        return member.display_name if member else "User"

    def _dispatch(self, loop, executor, inflight):
        """Start transcription for every stream whose previous chunk has finished."""
        if self.streams.device == ROCM_DEVICE:
            # A batch shares one future (and model lease) across its speakers.
            for _ in range(self.parallelism - len(set(inflight.values()))):
                batch = self._take_chunks(ROCM_BATCH_SIZE, inflight)
                if not batch:
                    break
                future = loop.run_in_executor(executor, self._transcribe_batch, batch)
                inflight.update((entry.user_id, future) for _, entry in batch)
                future.add_done_callback(self._wake_worker)
            return
        for stream, entry in self._take_chunks(self.parallelism - len(inflight), inflight):
            future = loop.run_in_executor(executor, self._transcribe_chunk, stream, entry)
            inflight[entry.user_id] = future
            future.add_done_callback(self._wake_worker)

    def _take_chunks(self, limit, inflight):
        busy = set(inflight)
        batch = []
        while len(batch) < limit:
            index = next(
                (i for i, entry in enumerate(self.pending) if entry.user_id not in busy), None
            )
            if index is None:
                break
            entry = self.pending[index]
            del self.pending[index]
            self.queued_bytes -= len(entry.pcm)
            user_id = entry.user_id
            stream = self.speaker_streams.get(user_id)
            if stream is None:
                stream = StreamingTranscriber(self.language, self.vad)
            if entry.endpoint:
                self.speaker_streams.pop(user_id, None)
            else:
                self.speaker_streams[user_id] = stream
            batch.append((stream, entry))
            if entry.queued_at is not None and entry.captured_at is not None:
                entry.timings.update(
                    buffering=max(0, entry.queued_at - entry.captured_at),
                    queue=asyncio.get_running_loop().time() - entry.queued_at,
                )
            self.inflight_chunks[user_id] = entry
            busy.add(user_id)
        return batch

    def _wake_worker(self, _future):
        self.work_ready.set()

    @staticmethod
    def _gate_chunk(stream, chunk):
        vad = stream.vad
        audio = prepare_speech(chunk.pcm, keep_quiet=vad)
        if audio is None:
            return "", None
        started = perf_counter()
        text, audio = stream.filter_audio(audio, vad=vad)
        if vad:
            chunk.timings["vad"] = perf_counter() - started
        return text, audio

    def _run_inference(self, operation, inputs, chunks):
        requested = perf_counter()

        def infer(model, data):
            wait = perf_counter() - requested
            for chunk in chunks:
                chunk.timings["model_wait"] = wait
            return operation(model, data)

        return self.streams.run(self.model_name, infer, inputs)

    def _transcribe_chunk(self, stream, chunk):
        output = []
        # Whisper pads every input to its 30 s window, so feeding a coalesced
        # 4 s chunk as one push costs about the same as 2 s. Splitting it into
        # chunk-sized pieces doubles the encoder passes exactly when the queue
        # is backed up, and drops any sub-chunk remainder at the boundary.
        prefix, audio = self._gate_chunk(stream, chunk)
        output.append(prefix)
        if audio is not None:
            def push(model, data):
                return stream.push(model, data, timings=chunk.timings)

            output.append(self._run_inference(push, audio, [chunk]))
        if chunk.endpoint:
            output.append(stream.finish())
        return "".join(output).strip()

    def _transcribe_batch(self, batch):
        inputs = []
        chunks = []
        results = {}
        errors = {}
        for stream, chunk in batch:
            results[chunk.user_id] = ""
            try:
                results[chunk.user_id], audio = self._gate_chunk(stream, chunk)
            except Exception as error:
                errors[chunk.user_id] = error
                continue
            if audio is not None:
                inputs.append((stream, audio))
                chunks.append(chunk)
        if inputs:
            def push(model, data):
                return StreamingTranscriber.push_batch(model, data, timings=[chunk.timings for chunk in chunks])

            try:
                texts, failures = self._run_inference(push, inputs, chunks)
            except Exception as error:
                errors.update((chunk.user_id, error) for chunk in chunks)
            else:
                for index, (chunk, text) in enumerate(zip(chunks, texts, strict=True)):
                    results[chunk.user_id] += text
                    if index in failures:
                        errors[chunk.user_id] = failures[index]
        for stream, chunk in batch:
            if chunk.endpoint or chunk.user_id in errors:
                try:
                    results[chunk.user_id] += stream.finish()
                except Exception as error:
                    errors.setdefault(chunk.user_id, error)
        return {user_id: (text.strip(), errors.get(user_id)) for user_id, text in results.items()}

    async def finish(self):
        if self._finish_task is None:
            self.closing = True
            # Finalize after queued audio, including speakers not dispatched yet.
            open_users = self.speaker_streams.keys() | {entry.user_id for entry in self.pending}
            for user_id in open_users:
                self._queue_endpoint(user_id)
            self.work_ready.set()
            self._finish_task = asyncio.create_task(self._finish())
        await asyncio.shield(self._finish_task)

    async def _finish(self):
        status = "failed"
        self.flush_gaps()
        self.add_marker("recording-stop", "transcription draining")
        try:
            try:
                if self.worker is not None:
                    await self.worker
                if self.pending_writes:
                    # Transcript writes are queued off the dispatch path; drain them
                    # before closing files so the archive and exports stay complete.
                    await asyncio.gather(*self.pending_writes, return_exceptions=True)
                self.add_marker("recording-end")
            finally:
                # The writer thread drains queued WAV frames and transcript lines before closing.
                await asyncio.get_running_loop().run_in_executor(self.io, self._close_files)
            if self.audio_error:
                raise self.audio_error
            if self.transcript_error:
                raise self.transcript_error
            status = "partial" if self.transcription_errors or self.wav_dropped_bytes else "complete"
        finally:
            try:
                await asyncio.get_running_loop().run_in_executor(self.io, write_status, self.directory, status)
            except OSError:
                log.exception("Could not save recording status in %s", self.directory)
            finally:
                self.transcript_finished = True
                self._notify_transcript_changed()
                _open_recordings.pop(self.directory, None)


class TranscribingVoiceClient(discord.VoiceClient):
    # Negotiate the authenticated RTP transport that our receiver implements.
    supported_modes = ("aead_xchacha20_poly1305_rtpsize",)

    def create_connection_state(self):
        self.speakers = {}
        self.recording = None
        self.timer = None
        self.finishing = None
        self._rtp_key = None
        self._rtp_cipher = None
        self._packet_lock = threading.Lock()
        self._pending_packets: deque[tuple[Recording, bytes, float]] = deque(maxlen=RTP_DISPATCH_BACKLOG)
        self._unmapped_packets: deque[tuple[int, Recording, bytes, float]] = deque(maxlen=RTP_SPEAKER_BACKLOG)
        self._voice_ready_at = float("-inf")
        self._packet_drain_scheduled = False
        self._receiving = False
        return VoiceConnectionState(self, hook=self._voice_event)

    async def on_voice_state_update(self, data):
        channel_id = data["channel_id"]
        if (self.recording is not None and channel_id is not None
                and int(channel_id) != self.recording.channel_id):
            self.recording.add_marker("channel-change", f"moved to channel {channel_id}")
            self.stop_recording()
        await super().on_voice_state_update(data)

    async def _voice_event(self, ws, message):
        op, data = message["op"], message["d"]
        if op == ws.READY:
            with self._packet_lock:
                self._voice_ready_at = self.loop.time()
                self._pending_packets.clear()
            self._unmapped_packets.clear()
            if self.recording is not None:
                self.recording.add_marker("reconnect", "voice gateway reconnected")
            self._clear_speakers()
            if not self._receiving:
                # Keep draining UDP between recordings so the next session
                # cannot pick up packets left behind in the socket buffer.
                self._connection.add_socket_listener(self._receive)
                self._receiving = True
        elif op == ws.SPEAKING:
            ssrc, user_id = int(data["ssrc"]), int(data["user_id"])
            previous = self.speakers.get(ssrc)
            if previous is None or previous.user_id != user_id:
                if previous:
                    self._retire_speaker(previous)
                # A user can switch SSRC without disconnecting. Retire the old
                # decoder and level window so both cannot consume the same user.
                for other_ssrc, other in list(self.speakers.items()):
                    if other_ssrc != ssrc and other.user_id == user_id:
                        self._retire_speaker(self.speakers.pop(other_ssrc))
                self.speakers[ssrc] = Speaker(user_id)
                self._replay_speaker_packets(ssrc)
        elif op == ws.CLIENT_DISCONNECT:
            user_id = int(data["user_id"])
            for ssrc, speaker in list(self.speakers.items()):
                if speaker.user_id == user_id:
                    self._retire_speaker(self.speakers.pop(ssrc))

    def start_recording(self, model_name, language=None, vad=None):
        if self.recording:
            return self.recording
        try:
            # Decoder construction loads libopus if it is available. Do this
            # before creating files or loading Whisper so a missing system
            # library is reported immediately instead of as silent decode errors.
            discord.opus.Decoder()
        except (discord.opus.OpusNotLoaded, OSError, RuntimeError) as error:
            raise RecordingUnavailable(
                "Opus decoding is unavailable. Install libopus (for example, "
                "`pacman -S opus`, `apt install libopus0`, or `brew install opus`) and restart the bot."
            ) from error
        self.recording = Recording(self.channel, model_name, language=language, vad=vad)
        self.recording.on_stream_available = self._retry_buffered_speaker
        self._next_keepalive = 0.0
        self._keepalive_counter = 0
        self._recording_tick()
        return self.recording

    def set_recording_exclusion(self, user_id, excluded):
        recording = self.recording
        if (user_id in recording.excluded) == excluded:
            return
        if not excluded:
            recording.resumed_at[user_id] = self.loop.time()
            recording.excluded.discard(user_id)
            recording.add_marker("include", user_id=user_id)
            return
        for speaker in self.speakers.values():
            if speaker.user_id == user_id:
                # Persist audio already captured and end its streaming hypothesis.
                self._drain_jitter(speaker)
                self._flush(speaker, force=True)
                self._clear_levels(speaker)
                speaker.sequence = speaker.decoder = None
                speaker.last_audio = 0
        recording.excluded.add(user_id)
        recording.add_marker("exclude", user_id=user_id)

    @staticmethod
    def _clear_levels(speaker):
        speaker.recent_audio.clear()
        speaker.level_buckets.clear()
        speaker.level_at = None

    @staticmethod
    def _prune_levels(speaker, now):
        while speaker.recent_audio and now - speaker.recent_audio[0][0] > LEVEL_RING_SECONDS:
            speaker.recent_audio.popleft()
        oldest = int((now - LEVEL_WINDOW) / LEVEL_BUCKET_SECONDS)
        while speaker.level_buckets and speaker.level_buckets[0][0] < oldest:
            speaker.level_buckets.popleft()

    @staticmethod
    def _record_level(speaker, now, pcm):
        """Keep recent PCM for VAD and a rolling peak in half-second buckets."""
        speaker.recent_audio.append((now, pcm))
        speaker.level_at = now
        samples = np.frombuffer(pcm, dtype="<i2")
        peak = max(int(samples.max()), -int(samples.min())) / 32768 if samples.size else 0.0
        bucket = int(now / LEVEL_BUCKET_SECONDS)
        if speaker.level_buckets and speaker.level_buckets[-1][0] == bucket:
            speaker.level_buckets[-1] = (bucket, max(speaker.level_buckets[-1][1], peak))
        else:
            speaker.level_buckets.append((bucket, peak))
        TranscribingVoiceClient._prune_levels(speaker, now)

    def level_snapshot(self, now, *, include_packets=True):
        """Return rolling peaks and, optionally, the PCM needed for speech detection."""
        levels = {}
        for speaker in self.speakers.values():
            if speaker.user_id in self.recording.excluded:
                continue
            TranscribingVoiceClient._prune_levels(speaker, now)
            peak = max((value for _, value in speaker.level_buckets), default=0.0)
            packets = tuple(
                packet for packet in speaker.recent_audio if now - packet[0] <= LEVEL_RING_SECONDS
            ) if include_packets else ()
            levels[speaker.user_id] = LevelWindow(peak, speaker.level_at, packets)
        return levels

    def _receive(self, packet: bytes) -> None:
        """Queue voice RTP from the socket thread for decoding on the event loop."""
        received_at = self.loop.time()
        recording = self.recording
        if recording is None or len(packet) < 32:
            return
        if packet[0] >> 6 != 2 or (packet[1] & 0x7F) != 120:
            return

        with self._packet_lock:
            if received_at < self._voice_ready_at or recording is not self.recording:
                return
            if not self._packet_drain_scheduled:
                self.loop.call_soon_threadsafe(self._decode_packets)
                self._packet_drain_scheduled = True
            # The bounded deque drops the oldest packet on overload.
            if len(self._pending_packets) == self._pending_packets.maxlen:
                dropped_recording, _, _ = self._pending_packets[0]
                dropped_recording.rtp_dispatch_dropped += 1
            self._pending_packets.append((recording, packet, received_at))

    def _decode_packets(self) -> None:
        with self._packet_lock:
            batch_size = min(len(self._pending_packets), RTP_DISPATCH_BATCH)
            batch = [self._pending_packets.popleft() for _ in range(batch_size)]
        for recording, packet, received_at in batch:
            try:
                self._decode(recording, packet, received_at)
            except Exception:
                log.exception("Unexpected voice packet decode failure")
        with self._packet_lock:
            # Keep the drain reserved through decoding so arrivals don't schedule a second one.
            if self._pending_packets:
                self.loop.call_soon(self._decode_packets)
            else:
                self._packet_drain_scheduled = False

    def _replay_speaker_packets(self, ssrc):
        # UDP and gateway events arrive independently. Keep the first few
        # packets until SPEAKING identifies the stream, without guessing a user.
        cutoff = self.loop.time() - RTP_SPEAKER_WAIT_SECONDS
        pending = self._unmapped_packets
        for _ in range(len(pending)):
            source, recording, packet, received_at = pending.popleft()
            if recording is not self.recording or received_at < cutoff:
                continue
            if source == ssrc:
                try:
                    self._decode(recording, packet, received_at, replay=True)
                except Exception:
                    log.exception("Unexpected voice packet decode failure")
            else:
                pending.append((source, recording, packet, received_at))

    def _decode(self, recording, packet, received_at, *, replay=False):
        if (recording is None or recording is not self.recording or not self.is_connected()
                or received_at < recording.started_at or self.channel.id != recording.channel_id):
            return
        if not replay:
            recording.rtp_received += 1
        sequence, timestamp, ssrc = struct.unpack_from(">HII", packet, 2)
        speaker = self.speakers.get(ssrc)
        if speaker is None:
            if not replay:
                self._unmapped_packets.append((ssrc, recording, packet, received_at))
            return
        if speaker.user_id in recording.excluded:
            return
        if received_at < recording.resumed_at.get(speaker.user_id, 0):
            return
        now = received_at
        # After an idle gap the sender may reuse its SSRC with a new sequence.
        # Only update the baseline once the packet authenticates and decodes.
        if speaker.sequence is not None and now - speaker.last_audio < RTP_RESYNC_SECONDS:
            advance = (sequence - speaker.sequence) % 65536
            if advance == 0 or advance >= 32768:
                speaker.jitter.pop(sequence, None)
                if advance == 0:
                    recording.rtp_duplicates += 1
                else:
                    # The jitter timer already released this range. Do not feed
                    # it back into the buffer or invent a huge loss gap.
                    recording.rtp_late += 1
                return

        # RTP-size mode authenticates the clear header, including the extension
        # preamble. Extension values are inside the encrypted payload.
        header_size = 12 + 4 * (packet[0] & 0x0F)
        extension_size = 0
        if packet[0] & 0x10:
            if len(packet) < header_size + 4:
                return
            extension_size = 4 * int.from_bytes(packet[header_size + 2:header_size + 4], "big")
            header_size += 4
        if len(packet) <= header_size + 20:
            return
        try:
            key = bytes(self.secret_key)
            if key != self._rtp_key:
                self._rtp_cipher = Aead(key)
                self._rtp_key = key
            nonce = packet[-4:] + RTP_NONCE_SUFFIX
            payload = self._rtp_cipher.decrypt(packet[header_size:-4], packet[:header_size], nonce)
            opus = payload[extension_size:]
            if packet[0] & 0x20:
                if not opus or not 0 < opus[-1] <= len(opus):
                    return
                opus = opus[:-opus[-1]]
            if not opus:
                return
        except (CryptoError, ValueError, RuntimeError, discord.opus.OpusError):
            recording.rtp_errors += 1
            if recording.rtp_errors == 1:
                log.debug("First voice packet decode failure of this recording", exc_info=True)
            return
        self._accept_frame(recording, speaker, sequence, timestamp, opus, received_at)

    def _accept_frame(self, recording, speaker, sequence, timestamp, opus, received_at):
        """Decode immediately when in order, otherwise hold briefly for reordering."""
        last = speaker.sequence
        if last is None or received_at - speaker.last_audio >= RTP_RESYNC_SECONDS:
            # A new talk spurt resets ordering. Frames still held from the old
            # spurt can no longer be placed; account for them instead of
            # silently dropping the jitter buffer.
            if speaker.jitter:
                held = len(speaker.jitter)
                recording.rtp_lost += held
                if held >= GAP_MARKER_PACKETS:
                    self._report_gap(recording, speaker.user_id, held, received_at)
            self._reset_jitter(speaker)
            speaker.highest_sequence = sequence
            self._decode_frame(recording, speaker, sequence, timestamp, opus, received_at)
            return
        if sequence in speaker.jitter:
            recording.rtp_duplicates += 1
            return
        if speaker.highest_sequence is None:
            speaker.highest_sequence = sequence
        else:
            ahead = (sequence - speaker.highest_sequence) % 65536
            if 0 < ahead < 32768:
                speaker.highest_sequence = sequence
            else:
                recording.rtp_reordered += 1
        if not speaker.jitter and sequence == (last + 1) % 65536:
            self._decode_frame(recording, speaker, sequence, timestamp, opus, received_at)
            return
        speaker.jitter[sequence] = (timestamp, opus, received_at)
        self._release_contiguous(recording, speaker)
        if not speaker.jitter:
            # The missing frame that kept the timer alive has arrived.
            self._cancel_jitter_timer(speaker)
            return
        newest = max((seq - speaker.sequence) % 65536 for seq in speaker.jitter)
        if newest > RTP_JITTER_FRAMES:
            # The gap is too large to be ordinary reordering. Release what we
            # have in order and account for the missing frames as lost.
            self._release_buffered(recording, speaker)
        elif speaker.jitter_timer is None:
            speaker.jitter_timer = self.loop.call_later(
                RTP_JITTER_SECONDS, self._release_jitter, speaker
            )

    def _release_contiguous(self, recording, speaker):
        while speaker.sequence is not None:
            next_sequence = (speaker.sequence + 1) % 65536
            frame = speaker.jitter.pop(next_sequence, None)
            if frame is None:
                return
            self._decode_frame(recording, speaker, next_sequence, *frame)

    def _release_buffered(self, recording, speaker):
        self._cancel_jitter_timer(speaker)
        while speaker.jitter and speaker.sequence is not None:
            sequence = min(speaker.jitter, key=lambda seq: (seq - speaker.sequence) % 65536)
            gap = (sequence - speaker.sequence - 1) % 65536
            if gap:
                recording.rtp_lost += gap
                if gap >= GAP_MARKER_PACKETS:
                    self._report_gap(
                        recording, speaker.user_id, gap, speaker.jitter[sequence][2]
                    )
            self._decode_frame(recording, speaker, sequence, *speaker.jitter.pop(sequence))

    def _report_gap(self, recording, user_id, packets, at):
        report = getattr(recording, "report_gap", None)
        if report is not None:
            report(user_id, packets, at)
        else:
            recording.add_marker(
                "gap", f"{packets} packet(s) missing", at=at, user_id=user_id,
            )

    def _release_jitter(self, speaker):
        speaker.jitter_timer = None
        recording = self.recording
        if recording is None or not any(entry is speaker for entry in self.speakers.values()):
            speaker.jitter.clear()
            return
        self._release_buffered(recording, speaker)

    @staticmethod
    def _cancel_jitter_timer(speaker):
        if speaker.jitter_timer is not None:
            speaker.jitter_timer.cancel()
            speaker.jitter_timer = None

    def _reset_jitter(self, speaker):
        self._cancel_jitter_timer(speaker)
        speaker.jitter.clear()
        speaker.highest_sequence = None

    def _drain_jitter(self, speaker):
        recording = self.recording
        if recording is not None and speaker.jitter:
            self._release_buffered(recording, speaker)
        self._reset_jitter(speaker)

    def _retire_speaker(self, speaker):
        """Flush and forget a stream whose SSRC no longer belongs to the user."""
        self._drain_jitter(speaker)
        self._flush(speaker, force=True)
        speaker.decoder = None
        self._clear_levels(speaker)
        speaker.sequence = None
        speaker.last_audio = 0

    def _decode_frame(self, recording, speaker, sequence, timestamp, opus, received_at):
        now = received_at
        # Mark the frame consumed even if decoding fails, so a recovery packet
        # cannot stall every later frame waiting for this sequence number.
        speaker.sequence = sequence
        if opus == b"\xf8\xff\xfe":
            self._record_level(speaker, now, b"")
            return
        try:
            session = self._connection.dave_session
            if self._connection.dave_protocol_version:
                if session is None or not session.ready:
                    return
                opus = session.decrypt(speaker.user_id, davey.MediaType.audio, opus)
            if speaker.decoder is None:
                speaker.decoder = _recording_decoder()
            pcm = speaker.decoder.decode(opus)
        except (CryptoError, ValueError, RuntimeError, discord.opus.OpusError,
                discord.opus.OpusNotLoaded):
            recording.rtp_errors += 1
            if recording.rtp_errors == 1:
                log.debug("First voice packet decode failure of this recording", exc_info=True)
            return

        recording.rtp_decoded += 1
        # RTP is decoded in sequence order; UDP arrival times can go backwards.
        if recording.last_decoded_at is None or now > recording.last_decoded_at:
            recording.last_decoded_at = now
        now = max(now, speaker.last_audio)
        if now - speaker.last_audio >= recording.pause_seconds:
            self._flush(speaker, force=True)
        speaker.last_audio = now
        self._record_level(speaker, now, pcm)
        if not speaker.pcm:
            speaker.buffer_started = now
        speaker.pcm.extend(pcm)
        if recording.ready_to_push(speaker):
            self._flush(speaker, endpoint=False)

    def _retry_buffered_speaker(self, recording, user_id):
        """Release ready PCM without waiting for another packet or pause tick."""
        if recording is not self.recording or user_id in recording.excluded:
            return
        for speaker in self.speakers.values():
            if speaker.user_id == user_id and speaker.pcm:
                self._flush_if_ready(recording, speaker, self.loop.time())
                return

    def _flush_if_ready(self, recording, speaker, now):
        if now - speaker.last_audio >= recording.pause_seconds:
            self._flush(speaker, force=True)
        elif recording.ready_to_push(speaker):
            self._flush(speaker, endpoint=False)

    def _recording_tick(self):
        recording = self.recording
        if recording is None:
            return
        now = self.loop.time()
        try:
            if now >= self._next_keepalive and self.is_connected():
                # WebSocket heartbeats don't keep the voice UDP mapping open.
                # Discord's UDP keepalive is an eight-byte counter, not RTP.
                self._next_keepalive = now + UDP_KEEPALIVE_SECONDS
                try:
                    self._connection.send_packet(self._keepalive_counter.to_bytes(8, "big"))
                except OSError:
                    log.debug("Could not send voice UDP keepalive", exc_info=True)
                else:
                    self._keepalive_counter += 1
            for speaker in self.speakers.values():
                self._prune_levels(speaker, now)
                if not (speaker.pcm or speaker.streaming):
                    continue
                self._flush_if_ready(recording, speaker, now)
        finally:
            # A failure in one flush must not stop checking for later pauses.
            self.timer = self.loop.call_later(PAUSE_CHECK_SECONDS, self._recording_tick)

    def _flush(self, speaker, *, endpoint=True, force=False):
        if not speaker.pcm and not speaker.streaming:
            return
        recording = self.recording
        if not force and recording is not None and recording.stream_busy(speaker.user_id):
            # Self-clocking: while this speaker's previous audio is still queued
            # or being transcribed, keep accumulating here instead of growing the
            # queue. The open stream makes the tick retry until it frees up.
            speaker.streaming = True
            if len(speaker.pcm) < MAX_HOLD_BYTES:
                return
        pcm = speaker.pcm
        speaker.pcm = bytearray()
        speaker.push_bytes = 0
        captured_at, speaker.buffer_started = speaker.buffer_started, None
        speaker.streaming = not endpoint
        recording.save_chunk(speaker.user_id, pcm, endpoint=endpoint, captured_at=captured_at)

    def _clear_speakers(self):
        for speaker in self.speakers.values():
            self._drain_jitter(speaker)
            self._flush(speaker, force=True)
        self.speakers.clear()

    def stop_recording(self):
        recording = self.recording
        if recording:
            self.timer.cancel()
            try:
                for speaker in self.speakers.values():
                    self._drain_jitter(speaker)
                    self._flush(speaker, force=True)
                    speaker.sequence = None
                    speaker.decoder = None
                    self._clear_levels(speaker)
            finally:
                recording.on_stream_available = None
                with self._packet_lock:
                    self.recording = None
                    self._pending_packets.clear()
                self._unmapped_packets.clear()
                self._rtp_cipher = self._rtp_key = None
                self.finishing = self.loop.create_task(recording.finish())
                _finalizing_recordings.add(self.finishing)
                self.finishing.add_done_callback(_finalizing_recordings.discard)
                self.finishing.add_done_callback(_log_finalize_error)
        return self.finishing

    def cleanup(self):
        try:
            self.stop_recording()
        finally:
            if self._receiving:
                self._connection.remove_socket_listener(self._receive)
                self._receiving = False
            super().cleanup()
