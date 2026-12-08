import asyncio
import contextlib
import io
import logging
import os
import sys
import threading
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import discord
import numpy as np

from vcbot import config, transcription as t, whisper_backend
from vcbot.archive import find_session
from vcbot.exports import (
    read_markers,
    read_segments,
    read_timeline,
)
from vcbot.vendor.whisper_streaming.whisper_online import (
    ASRBase,
    FasterWhisperASR,
    HypothesisBuffer,
    OnlineASRProcessor,
)


class RecordingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        settings = replace(config.Settings(), recordings_dir=Path(root), whisper_workers=2)
        self.enterContext(patch.object(config, "settings", settings))
        self.pool = Mock(max_streams=2, device="cpu")
        self.enterContext(patch.object(t, "get_stream_pool", return_value=self.pool))
        self.channel = SimpleNamespace(id=17, guild=SimpleNamespace(get_member=lambda _: None))

    async def test_cancelled_worker_still_drains_and_closes_recording_files(self):
        recording = t.Recording(self.channel, "base")
        pcm = bytes(3840)
        recording.save_chunk(1, pcm)
        recording.worker.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await recording.finish()
        self.assertTrue(recording.transcript.closed)
        self.assertEqual(self.archive_entry(recording).status, "failed")
        with wave.open(str(recording.directory / "1.wav"), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)

    def archive_entry(self, recording):
        return find_session(recording.directory.parent, recording.directory.name)

    async def test_audio_only_saves_each_speaker_without_transcript_or_inference_worker(self):
        pcm = b"\x01\x02\x03\x04" * 960
        with patch.object(t, "get_stream_pool") as pool, patch.object(t, "get_executor") as executor:
            recording = t.Recording(self.channel, None)
            recording.save_chunk(1, bytearray(pcm), endpoint=False)
            recording.save_chunk(2, pcm)
            recording.excluded.add(3)
            recording.save_chunk(3, pcm)
            await recording.finish()
        pool.assert_not_called()
        executor.assert_not_called()
        self.assertIsNone(recording.worker)
        self.assertFalse(recording.pending)
        self.assertFalse((recording.directory / "transcript.txt").exists())
        self.assertFalse((recording.directory / "3.wav").exists())
        self.assertEqual(recording.wav_only_bytes, 2 * len(pcm))
        self.assertIn("audio only", recording.diagnostics()[0])
        for user in (1, 2):
            with wave.open(str(recording.directory / f"{user}.wav"), "rb") as wav:
                self.assertEqual(wav.readframes(wav.getnframes()), pcm)
        session = self.archive_entry(recording)
        self.assertTrue(session.audio_only)
        self.assertEqual(session.status, "complete")
        self.assertIsNone(session.transcript)

    async def test_archive_reuses_pcm_ownership_when_transcription_does_not_queue_it(self):
        recording = t.Recording(self.channel, None)
        pcm = bytearray(3840)
        with patch.object(recording.io, "submit") as submit:
            recording.save_chunk(1, pcm, endpoint=False)
        self.assertIs(submit.call_args.args[2], pcm)
        recording._release_wav_backlog(len(pcm))
        await recording.finish()

    async def test_timeline_records_capture_offsets_for_archived_audio(self):
        recording = t.Recording(self.channel, None)
        recording.save_chunk(1, bytes(3840), captured_at=recording.started_at + 5)
        await recording.finish()
        timeline = read_timeline(recording.directory)[1]
        self.assertEqual(len(timeline), 1)
        wav, capture, duration = timeline[0]
        self.assertEqual(wav, 0.0)
        self.assertAlmostEqual(capture, 5.0, places=2)
        self.assertAlmostEqual(duration, 3840 / t.PCM_BYTES_PER_SECOND, places=4)

    async def test_stalled_writer_bounds_pcm_across_recordings(self):
        first = t.Recording(self.channel, None)
        second = t.Recording(self.channel, None)
        pcm = bytes(3840)
        release = threading.Event()
        first.io.submit(release.wait, 5)
        try:
            with patch.object(t, "MAX_WAV_BACKLOG_BYTES", len(pcm)):
                first.save_chunk(1, pcm)
                second.save_chunk(2, pcm)
            self.assertEqual(first.wav_backlog_bytes, len(pcm))
            self.assertEqual(second.wav_dropped_bytes, len(pcm))
        finally:
            release.set()
            await asyncio.gather(first.finish(), second.finish())
        self.assertEqual(first.wav_backlog_bytes, 0)
        self.assertEqual(self.archive_entry(first).status, "complete")
        self.assertEqual(self.archive_entry(second).status, "partial")

    async def test_large_track_rotates_without_losing_samples(self):
        recording = t.Recording(self.channel, None)
        pcm = bytes(range(40))
        with patch.object(t, "MAX_WAV_PART_BYTES", 16):
            recording.save_chunk(1, pcm[:12])
            recording.save_chunk(1, pcm[12:])
            await recording.finish()
        parts = ("1.wav", "1.part0002.wav", "1.part0003.wav")
        archived = []
        for name in parts:
            with wave.open(str(recording.directory / name), "rb") as wav:
                archived.append(wav.readframes(wav.getnframes()))
        self.assertEqual([len(part) for part in archived], [16, 16, 8])
        self.assertEqual(b"".join(archived), pcm)
        self.assertEqual(self.archive_entry(recording).status, "complete")

    async def test_wav_writer_uses_a_large_buffered_file_and_closes_it(self):
        recording = t.Recording(self.channel, None)
        calls = []
        original_open = Path.open

        def tracking_open(path, *args, **kwargs):
            calls.append((path.name, args, kwargs))
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", tracking_open):
            recording._write_audio(1, bytes(3840), True)
            handle = recording.tracks[1].file
            self.assertIsNotNone(handle)
            await recording.finish()
        self.assertTrue(any(
            name == "1.wav" and args == ("wb",)
            and kwargs.get("buffering") == t.WAV_WRITE_BUFFER_BYTES
            for name, args, kwargs in calls
        ))
        self.assertTrue(handle.closed)

    async def test_wav_writes_are_split_into_aligned_blocks(self):
        recording = t.Recording(self.channel, None)
        writer = Mock()
        pcm = bytes(t.WAV_WRITE_BLOCK_BYTES + 12)
        with patch.object(t.wave, "open", return_value=writer):
            recording._write_audio(1, pcm, True)
            await recording.finish()
        sizes = [len(call.args[0]) for call in writer.writeframes.call_args_list]
        self.assertEqual(sizes, [t.WAV_WRITE_BLOCK_BYTES, 12])
        self.assertTrue(all(size % t.WAV_FRAME_BYTES == 0 for size in sizes))

    async def test_archive_distinguishes_active_finalizing_and_complete(self):
        release = asyncio.Event()

        async def wait_for_release(_):
            await release.wait()

        with patch.object(t.Recording, "_write_transcripts", side_effect=wait_for_release):
            recording = t.Recording(self.channel, "base")
            active_entry = self.archive_entry(recording)
            self.assertEqual(await t.session_status(active_entry), "active")
            finish = asyncio.create_task(recording.finish())
            try:
                await asyncio.sleep(0)
                self.assertEqual(await t.session_status(active_entry), "finalizing")
            finally:
                release.set()
                await finish
        self.assertEqual(self.archive_entry(recording).status, "complete")
        self.assertEqual(await t.session_status(active_entry), "complete")

    async def test_overload_preserves_wav_and_silence_skips_inference(self):
        # Run both bounds independently before yielding to the consumer.
        for chunk_size, accepted in [(3840, 32), (10 * t.PCM_BYTES_PER_SECOND, 6)]:
            with self.subTest(chunk_size=chunk_size):
                recording = t.Recording(self.channel, "base")
                pcm = bytes(chunk_size)
                with self.assertLogs(t.log, level="WARNING"):
                    for user_id in range(accepted + 1):
                        recording.save_chunk(user_id, pcm)
                self.assertEqual(recording.dropped_bytes, chunk_size)
                self.assertEqual(recording.queued_bytes, accepted * chunk_size)
                await asyncio.wait_for(recording.finish(), 10)
                self.assertEqual(recording.queued_bytes, 0)
                self.assertEqual(recording.wav_only_bytes, chunk_size)
                self.assertEqual(recording.transcript_path.read_text(), "")
                self.assertEqual(recording.transcription_errors, 0)
                self.pool.run.assert_not_called()
                with wave.open(str(recording.directory / f"{accepted}.wav"), "rb") as wav:
                    self.assertEqual(wav.getframerate(), 48000)
                    self.assertEqual(wav.getnchannels(), 2)
                    self.assertEqual(wav.readframes(wav.getnframes()), pcm)

    async def test_vad_skips_model_lease_and_preserves_wav(self):
        recording = t.Recording(self.channel, "base", vad=True)
        tone = (3000 * np.sin(np.arange(48000) * 2 * np.pi * 440 / 48000)).astype("<i2")
        pcm = np.repeat(tone, 2).tobytes()
        with patch.object(whisper_backend, "get_speech_timestamps", return_value=[]) as detect:
            recording.save_chunk(1, pcm)
            await recording.finish()
        detect.assert_called_once()
        self.pool.run.assert_not_called()
        self.assertEqual(recording.vad_skipped_chunks, 1)
        health = "\n".join(recording.health([], asyncio.get_running_loop().time()))
        self.assertIn("Recent latency (p95)", health)
        self.assertIn("VAD chunks skipped before Whisper:** 1", health)
        with wave.open(str(recording.directory / "1.wav"), "rb") as wav:
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)

    async def test_health_counts_buffered_and_pending_audio_and_reports_wav_errors(self):
        recording = t.Recording(self.channel, "base")
        now = recording.started_at + 8
        speaker = t.Speaker(1, pcm=bytearray(t.PCM_BYTES_PER_SECOND), buffer_started=now - 3)
        recording.save_chunk(2, bytes(2 * t.PCM_BYTES_PER_SECOND), captured_at=now - 5)
        recording.audio_error = OSError("Disk full")
        health = "\n".join(recording.health([speaker], now))
        self.assertIn("8.0s elapsed", health)
        self.assertIn("oldest unfinished audio 5.0s old", health)
        self.assertIn("3.0s awaiting inference", health)
        self.assertIn("WAV error", health)
        with self.assertRaises(OSError):
            await recording.finish()

    async def test_gap_markers_coalesce_per_speaker_within_the_window(self):
        recording = t.Recording(self.channel, None)
        start = recording.started_at
        recording.report_gap(1, 8, at=start + 1)
        recording.report_gap(1, 4, at=start + 1.2)
        recording.report_gap(1, 9, at=start + 3)
        recording.report_gap(2, 6, at=start + 1.1)
        self.assertEqual(len(recording.pending_gaps), 2)
        await recording.finish()
        gaps = [marker for marker in read_markers(recording.directory) if marker.get("kind") == "gap"]
        gaps.sort(key=lambda gap: gap["time"])
        self.assertEqual([(gap["speaker"], gap["packets"]) for gap in gaps], [(1, 12), (2, 6), (1, 9)])
        self.assertTrue(all("packet(s) missing" in gap["label"] for gap in gaps))

    async def test_health_exposes_jitter_loss_and_gap_timeline(self):
        recording = t.Recording(self.channel, None)
        recording.rtp_decoded = 90
        recording.rtp_lost = 10
        recording.rtp_late = 2
        speaker = t.Speaker(1, jitter={1: (1, b"a", 1.0), 2: (2, b"b", 1.0)})
        recording.report_gap(1, 10, at=recording.started_at + 2)
        recording.flush_gaps()
        health = "\n".join(recording.health([speaker], recording.started_at + 3))
        self.assertIn("2 held in jitter", health)
        self.assertIn("10 lost (10.0%)", health)
        self.assertIn("2 late", health)
        self.assertIn("Gap timeline", health)
        self.assertIn("user 1 (10 packet(s))", health)
        await recording.finish()

    async def test_busy_speaker_does_not_block_other_speakers_or_reorder_endpoints(self):
        entered = asyncio.Event()
        second_finished = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        class Processor:
            def __init__(self, language=None, vad=None):
                self.language = language
                self.vad = vad
                self.calls = 0

            def filter_audio(self, audio, *, vad):
                return "", audio

            def push(self, _model, _audio, *, timings=None):
                self.calls += 1
                return ""

            def finish(self):
                return f"{self.calls} chunks"

        def run(_name, operation, audio):
            if not entered.is_set():
                loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError("test did not release first speaker")
            else:
                loop.call_soon_threadsafe(second_finished.set)
            return operation(None, audio)

        self.pool.run.side_effect = run
        self.enterContext(patch.object(t, "StreamingTranscriber", Processor))
        samples = (3000 * np.sin(np.arange(4800) * 2 * np.pi * 440 / 48000)).astype("<i2")
        pcm = np.repeat(samples, 2).tobytes()
        recording = t.Recording(self.channel, "base")
        recording.save_chunk(1, pcm, endpoint=False)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            recording.save_chunk(1, pcm, endpoint=False)
            recording.save_chunk(1, b"", endpoint=True)
            recording.save_chunk(1, pcm, endpoint=False)
            recording.save_chunk(2, pcm)
            await asyncio.wait_for(second_finished.wait(), 5)
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(recording.finish(), recording.finish()), 10)
        self.assertEqual(recording.transcription_errors, 0)
        lines = recording.transcript_path.read_text().splitlines()
        self.assertEqual([s for s in lines if "(1)" in s], ["User (1): 2 chunks", "User (1): 1 chunks"])
        self.assertIn("User (2): 1 chunks", lines)
        self.assertEqual(t.transcript_tail(17, 2), "\n".join(lines[-2:]))

    def make_live_receiver(self, recording, speaker):
        client = t.TranscribingVoiceClient
        voice = object.__new__(client)
        voice.loop = asyncio.get_running_loop()
        voice.recording = recording
        voice.timer = Mock()
        voice.speakers = {17: speaker}
        voice._packet_lock = threading.Lock()
        voice._pending_packets = []
        voice._unmapped_packets = []
        recording.on_stream_available = voice._retry_buffered_speaker
        return voice

    async def test_ready_buffer_dispatches_without_tick_or_transcript_write_completion(self):
        recording = t.Recording(self.channel, "base")
        recording.chunk_bytes = 4
        recording.pause_seconds = 60
        speaker = t.Speaker(1, pcm=bytearray(b"next"), last_audio=recording.started_at)
        voice = self.make_live_receiver(recording, speaker)
        second_push = asyncio.Event()
        writer_started = asyncio.Event()
        release = threading.Event()
        pushes = []
        write = recording._write_transcript

        def delayed_write(*args):
            voice.loop.call_soon_threadsafe(writer_started.set)
            if not release.wait(5):
                raise TimeoutError("transcript write was not released")
            write(*args)

        def transcribe(_, chunk):
            pushes.append(bytes(chunk.pcm))
            if chunk.pcm == b"next":
                voice.loop.call_soon_threadsafe(second_push.set)
            return "text" if chunk.pcm else ""

        with (
            patch.object(recording, "_write_transcript", side_effect=delayed_write),
            patch.object(recording, "_transcribe_chunk", side_effect=transcribe),
        ):
            try:
                recording.save_chunk(1, b"prev", endpoint=False)
                await asyncio.wait_for(writer_started.wait(), 2)
                await asyncio.wait_for(second_push.wait(), 2)
            finally:
                release.set()
                await voice.stop_recording()
        self.assertEqual(pushes, [b"prev", b"next", b""])
        self.assertEqual(recording.dropped_bytes, 0)

    async def test_stop_with_inflight_audio_drains_retained_pcm_exactly_once(self):
        recording = t.Recording(self.channel, "base")
        speaker = t.Speaker(1, pcm=bytearray(b"tail"), last_audio=recording.started_at)
        voice = self.make_live_receiver(recording, speaker)
        entered = asyncio.Event()
        release = threading.Event()
        pushes = []

        def transcribe(_, chunk):
            pushes.append((bytes(chunk.pcm), chunk.endpoint))
            if chunk.pcm == b"prev":
                voice.loop.call_soon_threadsafe(entered.set)
                if not release.wait(5):
                    raise TimeoutError("inference was not released")
            return ""

        with patch.object(recording, "_transcribe_chunk", side_effect=transcribe):
            try:
                recording.save_chunk(1, b"prev", endpoint=False)
                await asyncio.wait_for(entered.wait(), 2)
            finally:
                finished = voice.stop_recording()
                release.set()
                await asyncio.wait_for(finished, 5)
        self.assertEqual(pushes, [(b"prev", False), (b"tail", True)])
        self.assertIsNone(recording.on_stream_available)
        with wave.open(str(recording.directory / "1.wav"), "rb") as wav:
            self.assertEqual(wav.readframes(2), b"prevtail")

    async def test_retry_failure_does_not_strand_another_speaker(self):
        recording = t.Recording(self.channel, "base")
        recording.parallelism = 1
        healthy = asyncio.Event()
        loop = asyncio.get_running_loop()

        def retry(_, user_id):
            if user_id == 1:
                raise ValueError("retry failed")

        def transcribe(_, chunk):
            if chunk.user_id == 2:
                loop.call_soon_threadsafe(healthy.set)
            return ""

        recording.on_stream_available = retry
        with (
            patch.object(recording, "_transcribe_chunk", side_effect=transcribe),
            self.assertLogs(t.log, "ERROR") as logs,
        ):
            try:
                for user_id in (1, 2):
                    recording.save_chunk(user_id, b"data")
                await asyncio.wait_for(healthy.wait(), 2)
            finally:
                await recording.finish()
        self.assertIn("user 1", logs.output[0])

    async def test_rocm_batches_ready_speakers_with_one_model_lease(self):
        self.pool.device = whisper_backend.ROCM_DEVICE
        self.pool.max_streams = 1
        asr = Mock(sep="")
        asr.ts_words.side_effect = lambda words: words
        asr.transcribe_batch.return_value = [[(0, 0.05, " first")], [(0, 0.05, " second")]]
        self.pool.run.side_effect = lambda _name, operation, inputs: operation(asr, inputs)
        samples = (3000 * np.sin(np.arange(4800) * 2 * np.pi * 440 / 48000)).astype("<i2")
        pcm = np.repeat(samples, 2).tobytes()
        recording = t.Recording(self.channel, "tiny")
        recording.save_chunk(1, pcm)
        recording.save_chunk(2, pcm)
        await asyncio.wait_for(recording.finish(), 5)

        self.pool.run.assert_called_once()
        asr.transcribe_batch.assert_called_once()
        self.assertEqual(len(asr.transcribe_batch.call_args.args[0]), 2)
        self.assertEqual(recording.transcription_errors, 0)
        self.assertEqual(recording.transcript_path.read_text().splitlines(), [
            "User (1): first", "User (2): second",
        ])
        for stage in ("queue", "model_wait", "whisper", "confirmation", "text_ready"):
            self.assertEqual(len(recording.latency[stage]), 2, stage)
        self.assertIsNotNone(recording.first_text_latency)

    async def test_rocm_dispatch_uses_second_worker_without_overlapping_a_speaker(self):
        self.pool.device = whisper_backend.ROCM_DEVICE
        recording = t.Recording(self.channel, "tiny")
        first_started = asyncio.Event()
        other_started = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()
        batches = []

        def process(batch):
            users = [chunk.user_id for _, chunk in batch]
            batches.append(users)
            if len(batches) == 1:
                loop.call_soon_threadsafe(first_started.set)
                if not release.wait(5):
                    raise TimeoutError("first batch was not released")
            else:
                loop.call_soon_threadsafe(other_started.set)
            return {user: ("", None) for user in users}

        with patch.object(recording, "_transcribe_batch", side_effect=process):
            try:
                recording.save_chunk(1, bytes(3840))
                recording.save_chunk(2, bytes(3840))
                await asyncio.wait_for(first_started.wait(), 2)
                recording.save_chunk(1, bytes(3840))
                recording.save_chunk(3, bytes(3840))
                await asyncio.wait_for(other_started.wait(), 2)
                self.assertEqual(batches, [[1, 2], [3]])
            finally:
                release.set()
                await asyncio.wait_for(recording.finish(), 5)
        self.assertEqual(batches[-1], [1])

    async def test_rocm_batch_failure_preserves_healthy_speaker(self):
        self.pool.device = whisper_backend.ROCM_DEVICE
        asr = Mock(sep="")
        asr.ts_words.side_effect = lambda words: words
        self.pool.run.side_effect = lambda _name, operation, inputs: operation(asr, inputs)

        def transcribe(requests):
            if any(len(audio) == 1600 for audio, *_ in requests):
                raise RuntimeError("speaker inference failed")
            return [[(0, 0.05, " recovered")]]

        asr.transcribe_batch.side_effect = transcribe
        samples = (3000 * np.sin(np.arange(9600) * 2 * np.pi * 440 / 48000)).astype("<i2")
        pcm = np.repeat(samples, 2).tobytes()
        recording = t.Recording(self.channel, "tiny", vad=False)
        recording.save_chunk(1, pcm[:len(pcm) // 2])
        recording.save_chunk(2, pcm)
        with self.assertLogs(t.log, "ERROR"):
            await asyncio.wait_for(recording.finish(), 5)

        self.pool.run.assert_called_once()
        self.assertEqual(
            [[len(audio) for audio, *_ in call.args[0]] for call in asr.transcribe_batch.call_args_list],
            [[1600, 3200], [1600], [3200]],
        )
        self.assertEqual(recording.transcription_errors, 1)
        self.assertEqual(recording.transcript_path.read_text().splitlines(), ["User (2): recovered"])

    async def test_blocked_stdout_does_not_stop_transcript_worker(self):
        recording = t.Recording(self.channel, "base")
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        release = threading.Event()

        def block_echo(line, **_):
            if line == "User (1): echo test":
                loop.call_soon_threadsafe(started.set)
                release.wait(timeout=5)

        with patch.object(recording, "_transcribe_chunk", return_value="echo test"), \
                patch("builtins.print", side_effect=block_echo):
            try:
                recording.save_chunk(1, bytes(3840))
                await asyncio.wait_for(started.wait(), 2)
                recording.save_chunk(1, bytes(3840))
                await asyncio.wait_for(recording.finish(), 2)
            finally:
                release.set()
                await recording.finish()
        self.assertEqual(recording.transcript_lines, 2)
        self.assertEqual(recording.transcript_path.read_text(), "User (1): echo test\n" * 2)

    async def test_segments_and_markers_are_capture_relative(self):
        recording = t.Recording(self.channel, "base")
        with patch.object(recording, "_transcribe_chunk", return_value="hello"):
            recording.save_chunk(1, bytes(3840))
            recording.mark("intro")
            await asyncio.wait_for(recording.finish(), 5)
        segments = read_segments(recording.directory)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["speaker"], 1)
        self.assertEqual(segments[0]["text"], "hello")
        self.assertGreaterEqual(segments[0]["start"], 0)
        self.assertAlmostEqual(segments[0]["end"] - segments[0]["start"], 3840 / t.PCM_BYTES_PER_SECOND)
        kinds = [marker["kind"] for marker in read_markers(recording.directory)]
        self.assertEqual(kinds[0], "recording-start")
        self.assertIn("mark", kinds)
        self.assertEqual(kinds[-1], "recording-end")

    async def test_transcript_write_error_reported_after_drain(self):
        recording = t.Recording(self.channel, "base")
        with patch.object(recording, "_transcribe_chunk", return_value="speech"), \
                patch.object(recording.transcript, "write", side_effect=OSError("disk full")), \
                patch.object(t, "_queue_transcript_echo") as echo:
            recording.save_chunk(1, bytes(3840))
            recording.save_chunk(1, bytes(3840))
            with self.assertRaisesRegex(OSError, "disk full"):
                await asyncio.wait_for(recording.finish(), 5)
        lines = [call.args for call in echo.call_args_list]
        self.assertEqual(lines, [("User (1): speech",)] * 2)
        self.assertEqual(recording.transcript_lines, 0)
        self.assertEqual(recording.queued_bytes, 0)

    async def test_recording_normalizes_the_requested_language(self):
        recording = t.Recording(self.channel, "base", language="Spanish")
        try:
            self.assertEqual(recording.language, "es")
            self.assertIn("`es`", recording.diagnostics()[0])
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_recording_reports_vad_state(self):
        recording = t.Recording(self.channel, "base", vad=True)
        try:
            self.assertTrue(recording.vad)
            self.assertIn("VAD on", recording.diagnostics()[0])
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_set_vad_updates_open_streams(self):
        recording = t.Recording(self.channel, "base", vad=False)
        recording.speaker_streams[7] = SimpleNamespace(vad=False, finish=lambda: "")
        try:
            self.assertTrue(recording.set_vad(True))
            self.assertTrue(recording.vad)
            self.assertTrue(recording.speaker_streams[7].vad)
            self.assertIn("VAD on", recording.diagnostics()[0])
            self.assertFalse(recording.set_vad(False))
            self.assertFalse(recording.speaker_streams[7].vad)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_disconnect_does_not_wait_for_transcript_drain(self):
        client = object.__new__(t.TranscribingVoiceClient)
        client.finishing = asyncio.create_task(asyncio.sleep(30))
        try:
            with patch.object(discord.VoiceClient, "disconnect", new=AsyncMock()):
                await asyncio.wait_for(client.disconnect(), 1)
            self.assertFalse(client.finishing.done())
        finally:
            client.finishing.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await client.finishing

    async def test_coalesced_chunk_is_transcribed_in_one_pass(self):
        self.pool.run.side_effect = lambda _name, operation, audio: operation(None, audio)
        rec = t.Recording(self.channel, "base")
        total = 2 * rec.chunk_bytes
        samples = (3000 * np.sin(np.arange(total // 4) * 2 * np.pi * 440 / 48000)).astype("<i2")
        pcm = bytearray(np.repeat(samples, 2).tobytes())
        self.assertEqual(len(pcm), total)
        pushes = []

        class Stream:
            vad = False

            def filter_audio(self, audio, *, vad):
                return "", audio

            def push(self, _model, audio, *, timings=None):
                pushes.append(audio.size)
                return ""

            def finish(self):
                return ""

        try:
            rec._transcribe_chunk(Stream(), t.SpeechChunk(1, pcm, False))
            # One push for the whole coalesced chunk, and no audio left behind.
            self.assertEqual(len(pushes), 1)
            self.assertAlmostEqual(pushes[0] / 16000, 2 * rec.chunk_bytes / t.PCM_BYTES_PER_SECOND, places=2)
        finally:
            await asyncio.wait_for(rec.finish(), 10)

    async def test_finalizer_chunk_without_timestamp_writes_plain_transcript_line(self):
        # A stream left open at stop produces a finalizer SpeechChunk with no PCM
        # and captured_at=None. Its finished text must still be written, without
        # the timestamped segment path crashing on `None - self.started_at`.
        recording = t.Recording(self.channel, "base")
        recording.speaker_streams[7] = SimpleNamespace(vad=False, finish=lambda: "tail")
        recording._queue_endpoint(7)
        with patch.object(recording, "_transcribe_chunk", return_value="tail"):
            await asyncio.wait_for(recording.finish(), 5)
        self.assertEqual(recording.transcript_lines, 1)
        self.assertEqual(recording.transcript_path.read_text(), "User (7): tail\n")
        self.assertEqual(read_segments(recording.directory), [])
        self.assertEqual(find_session(recording.directory.parent, recording.directory.name).status, "complete")


class WhisperOnlineTests(unittest.TestCase):
    def test_asr_base_raises_not_implemented_error(self):
        class DummyASR(ASRBase):
            pass

        with self.assertRaises(NotImplementedError):
            DummyASR("en")

    def test_faster_whisper_ts_words_skips_no_speech_and_none_words(self):
        asr = FasterWhisperASR.__new__(FasterWhisperASR)
        segments = [
            SimpleNamespace(
                no_speech_prob=0.95,
                words=[SimpleNamespace(start=0.0, end=0.5, word=" noise")],
            ),
            SimpleNamespace(no_speech_prob=0.1, words=None),
            SimpleNamespace(
                no_speech_prob=0.1,
                words=[SimpleNamespace(start=0.5, end=1.0, word=" hello")],
            ),
        ]
        self.assertEqual(asr.ts_words(segments), [(0.5, 1.0, " hello")])

    def test_hypothesis_buffer_prefers_longest_overlapping_ngram(self):
        hb = HypothesisBuffer()
        hb.commited_in_buffer.extend([(0.0, 0.4, "the"), (0.4, 0.8, "the")])
        hb.last_commited_time = 0.8
        hb.insert([(0.75, 0.9, "the"), (0.9, 1.1, "the"), (1.1, 1.4, "world")], offset=0.0)
        self.assertEqual(list(hb.new), [(1.1, 1.4, "world")])

    def test_online_processor_prompt_includes_last_committed_word_and_finish_is_idempotent(self):
        class FakeASR:
            sep = " "

            def __init__(self):
                self.prompts = []
                self.calls = 0

            def transcribe(self, audio, init_prompt=""):
                self.prompts.append((init_prompt, len(audio)))
                self.calls += 1
                if self.calls == 1:
                    return [(0.0, 1.0, "hello"), (1.0, 2.0, "there")]
                if self.calls == 2:
                    return [(0.0, 1.0, "hello"), (1.0, 2.0, "world")]
                return [(0.0, 1.0, "again"), (1.0, 2.0, "friend")]

            def ts_words(self, res):
                return res

            def segments_end_ts(self, _res):
                return [1.0, 2.0]

        asr = FakeASR()
        online = OnlineASRProcessor(asr, buffer_trimming=("segment", 1))
        chunk = np.zeros(16000, dtype=np.float32)

        online.insert_audio_chunk(chunk)
        self.assertEqual(online.process_iter(), (None, None, ""))
        online.insert_audio_chunk(chunk)
        # Second pass confirms "hello" (0..1s) and trims the first 1s segment.
        self.assertEqual(online.process_iter(), (0.0, 1.0, "hello"))
        self.assertAlmostEqual(online.buffer_time_offset, 1.0)
        # Single committed word before buffer_time_offset must be included in prompt.
        self.assertEqual(online.prompt()[0], "hello")

        online.insert_audio_chunk(chunk)
        online.process_iter()
        first_finish = online.finish()
        self.assertEqual(first_finish[2], "again friend")
        # Calling finish() again without new audio must not emit duplicate text.
        self.assertEqual(online.finish(), (None, None, ""))

    def test_words_to_sentences_handles_single_word_sentences_and_missing_words(self):
        tokenizer = SimpleNamespace(split=lambda text: ["Wait.", "Hello world."])
        online = OnlineASRProcessor(
            SimpleNamespace(sep=" "),
            tokenizer=tokenizer,
            buffer_trimming=("sentence", 15),
        )
        words = [(0.0, 0.5, "Wait."), (0.6, 1.0, "Hello"), (1.0, 1.5, "world.")]
        self.assertEqual(
            online.words_to_sentences(words),
            [(0.0, 0.5, "Wait."), (0.6, 1.5, "Hello world.")],
        )

    def test_streaming_transcriber_caps_uncommitted_buffer_using_pending_samples(self):
        transcriber = whisper_backend.StreamingTranscriber()
        asr = SimpleNamespace(
            sep="",
            transcribe_kargs={},
            transcribe=lambda _audio, init_prompt="": [],
            ts_words=lambda _res: [(0.0, 1.0, " tail")],
            segments_end_ts=lambda _res: [1.0],
        )
        big = np.zeros(16 * 16000, dtype=np.float32)
        self.assertEqual(transcriber.push(asr, big), "")
        # Pushing past 30s flushes pending uncommitted words before transcribing the new chunk.
        self.assertEqual(transcriber.push(asr, big), " tail")


class WhisperLanguageTests(unittest.TestCase):
    def test_normalize_accepts_codes_names_and_auto(self):
        cases = {
            None: "auto",
            "": "auto",
            "auto": "auto",
            "en": "en",
            "EN-us": "en",
            "Spanish": "es",
            "zh_CN": "zh",
            "mandarin": "zh",
            "flemish": "nl",
        }
        for value, expected in cases.items():
            with self.subTest(value=value):
                self.assertEqual(config.normalize_whisper_language(value), expected)
        with self.assertRaises(ValueError):
            config.normalize_whisper_language("klingon")

    def test_startup_normalizes_the_language_from_the_environment(self):
        with patch.dict(os.environ, {"WHISPER_LANGUAGE": "Spanish"}):
            token, settings = config.parse_startup(config.argument_parser(), ["--token", "x"])
        self.assertEqual(token, "x")
        self.assertEqual(settings.whisper_language, "es")

    def test_startup_rejects_an_unknown_language_from_the_environment(self):
        with patch.dict(os.environ, {"WHISPER_LANGUAGE": "klingon"}):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                config.parse_startup(config.argument_parser(), ["--token", "x"])

    def test_faster_whisper_passes_the_language_instead_of_detecting_it(self):
        asr = FasterWhisperASR.__new__(FasterWhisperASR)
        asr.transcribe_kargs = {}
        asr.model = Mock()
        asr.model.transcribe.return_value = ([], None)
        audio = np.zeros(16000, dtype=np.float32)

        asr.original_language = "es"
        self.assertEqual(asr.transcribe(audio), [])
        self.assertEqual(asr.model.transcribe.call_args.kwargs["language"], "es")

        asr.original_language = None
        asr.transcribe(audio)
        self.assertIsNone(asr.model.transcribe.call_args.kwargs["language"])

        asr.transcribe(audio, language="auto")
        self.assertIsNone(asr.model.transcribe.call_args.kwargs["language"])

    def test_startup_reads_vad_from_the_environment(self):
        self.assertFalse(config.Settings().whisper_vad)
        with patch.dict(os.environ, {"WHISPER_VAD": "1"}):
            _, settings = config.parse_startup(config.argument_parser(), ["--token", "x"])
        self.assertTrue(settings.whisper_vad)

    def test_streaming_transcriber_applies_and_restores_the_model_language(self):
        class Recorder:
            sep = ""
            original_language = "en"

            def __init__(self):
                self.seen = []
                self.transcribe_kargs = {"vad_filter": True}

            def transcribe(self, audio, init_prompt=""):
                self.seen.append(self.original_language)
                return []

            def ts_words(self, _res):
                return []

            def segments_end_ts(self, _res):
                return []

        audio = np.zeros(16000, dtype=np.float32)
        asr = Recorder()
        whisper_backend.StreamingTranscriber("French").push(asr, audio)
        self.assertEqual(asr.seen, ["fr"])
        # The pooled model is shared, so its language must not stay modified.
        self.assertEqual(asr.original_language, "en")

        whisper_backend.StreamingTranscriber("auto").push(asr, audio)
        self.assertEqual(asr.seen, ["fr", None])
        self.assertEqual(asr.original_language, "en")

    def test_streaming_transcriber_disables_pooled_model_vad_and_restores_flag(self):
        class Recorder:
            sep = ""
            original_language = "en"

            def __init__(self):
                self.seen = []
                self.transcribe_kargs = {"vad_filter": True}

            def transcribe(self, audio, init_prompt=""):
                self.seen.append(self.transcribe_kargs.get("vad_filter"))
                return []

            def ts_words(self, _res):
                return []

            def segments_end_ts(self, _res):
                return []

        audio = np.zeros(16000, dtype=np.float32)
        asr = Recorder()
        whisper_backend.StreamingTranscriber(vad=True).push(asr, audio)
        self.assertEqual(asr.seen, [False])
        # The pooled model is shared, so the flag must not stay behind.
        self.assertTrue(asr.transcribe_kargs["vad_filter"])

    def test_streaming_vad_reuses_only_a_short_tail_without_shifting_timestamps(self):
        stream = whisper_backend.StreamingTranscriber(vad=True)
        quiet = np.full(16000, 0.001, dtype=np.float32)
        speech = np.ones(16000, dtype=np.float32)
        with patch.object(whisper_backend, "get_speech_timestamps", side_effect=[
            [], [{"start": 0, "end": 16000}], [{"start": 0, "end": 16000}], [],
        ]) as detect:
            self.assertEqual(stream.filter_audio(quiet, vad=True), ("", None))
            _, first = stream.filter_audio(speech, vad=True)
            self.assertEqual(first.size, 19200)
            np.testing.assert_array_equal(first[:3200], quiet[-3200:])
            self.assertAlmostEqual(stream._online.buffer_time_offset, 0.8)
            _, second = stream.filter_audio(speech, vad=True)
            self.assertIs(second, speech)
            self.assertEqual(stream.filter_audio(quiet, vad=True), ("", None))
        self.assertEqual([call.args[0].size for call in detect.call_args_list], [16000] * 4)
        self.assertIs(detect.call_args.args[0], quiet)


class BackpressureTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        settings = replace(config.Settings(), recordings_dir=Path(root), whisper_workers=2)
        self.enterContext(patch.object(config, "settings", settings))
        self.pool = Mock(max_streams=2, device="cpu")
        self.enterContext(patch.object(t, "get_stream_pool", return_value=self.pool))
        self.channel = SimpleNamespace(id=17, guild=SimpleNamespace(get_member=lambda _: None))

    async def test_buffer_grows_while_a_stream_is_busy_and_resets_after_push(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        recording.inflight[1] = Mock()
        try:
            for factor, expected in zip((1, 2, 4, 8), (2, 4, 4, 4), strict=True):
                speaker.pcm = bytearray(factor * recording.chunk_bytes)
                self.assertFalse(recording.ready_to_push(speaker))
                self.assertEqual(speaker.push_bytes, expected * recording.chunk_bytes)
            self.assertTrue(speaker.streaming)

            del recording.inflight[1]
            speaker.pcm = bytearray(6 * recording.chunk_bytes)
            self.assertTrue(recording.ready_to_push(speaker))
            t.TranscribingVoiceClient._flush(client, speaker, endpoint=False)
            self.assertEqual(recording.queued_bytes, 6 * recording.chunk_bytes)
            self.assertEqual(speaker.push_bytes, 0)
            self.assertEqual(speaker.pcm, bytearray())
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_free_stream_pushes_at_the_base_buffer(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        speaker.pcm = bytearray(recording.chunk_bytes - 1)
        self.assertFalse(recording.ready_to_push(speaker))
        speaker.pcm.append(0)
        self.assertTrue(recording.ready_to_push(speaker))
        try:
            t.TranscribingVoiceClient._flush(client, speaker, endpoint=False)
            self.assertEqual(recording.queued_bytes, recording.chunk_bytes)
            self.assertEqual(speaker.push_bytes, 0)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_forced_pause_flush_resets_the_grown_target(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        speaker.pcm = bytearray(2 * recording.chunk_bytes)
        speaker.push_bytes = 4 * recording.chunk_bytes
        try:
            t.TranscribingVoiceClient._flush(client, speaker, force=True)
            self.assertEqual(recording.queued_bytes, 2 * recording.chunk_bytes)
            self.assertEqual(speaker.push_bytes, 0)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_buffer_seconds_override_the_legacy_chunk_setting(self):
        settings = replace(
            config.Settings(),
            recordings_dir=Path(self.enterContext(TemporaryDirectory())),
            whisper_workers=2,
            whisper_buffer_seconds=1.5,
            whisper_chunk_seconds=9,
        )
        self.enterContext(patch.object(config, "settings", settings))
        recording = t.Recording(self.channel, "base")
        try:
            self.assertEqual(recording.chunk_bytes, round(1.5 * t.PCM_BYTES_PER_SECOND))
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_flush_holds_audio_while_the_speaker_stream_is_busy(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        speaker.pcm = bytearray(recording.chunk_bytes)
        try:
            # One chunk per speaker is in flight, so the next one must wait here.
            recording.inflight[1] = Mock()
            t.TranscribingVoiceClient._flush(client, speaker, endpoint=False)
            self.assertEqual(len(speaker.pcm), recording.chunk_bytes)
            self.assertTrue(speaker.streaming)
            self.assertEqual(recording.queued_bytes, 0)
            self.assertEqual(list(recording.pending), [])

            # As soon as the previous chunk finishes the held audio is queued.
            del recording.inflight[1]
            t.TranscribingVoiceClient._flush(client, speaker, endpoint=False)
            self.assertEqual(speaker.pcm, bytearray())
            self.assertEqual(recording.queued_bytes, recording.chunk_bytes)
            self.assertEqual(len(recording.pending), 1)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_other_speakers_are_not_blocked_by_a_busy_one(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        busy, free = t.Speaker(1), t.Speaker(2)
        busy.pcm = bytearray(recording.chunk_bytes)
        free.pcm = bytearray(recording.chunk_bytes)
        try:
            recording.inflight[1] = Mock()
            t.TranscribingVoiceClient._flush(client, busy, endpoint=False)
            t.TranscribingVoiceClient._flush(client, free, endpoint=False)
            self.assertEqual(len(busy.pcm), recording.chunk_bytes)
            # Only the idle speaker's audio was handed to the queue.
            self.assertEqual(free.pcm, bytearray())
            self.assertEqual([entry.user_id for entry in recording.pending], [2])
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_forced_flush_ignores_backpressure(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        speaker.pcm = bytearray(recording.chunk_bytes)
        try:
            recording.inflight[1] = Mock()
            t.TranscribingVoiceClient._flush(client, speaker, force=True)
            self.assertEqual(speaker.pcm, bytearray())
            self.assertEqual(recording.queued_bytes, recording.chunk_bytes)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_hold_stops_at_the_cap(self):
        recording = t.Recording(self.channel, "base")
        client = SimpleNamespace(recording=recording)
        speaker = t.Speaker(1)
        speaker.pcm = bytearray(t.MAX_HOLD_BYTES)
        try:
            recording.inflight[1] = Mock()
            t.TranscribingVoiceClient._flush(client, speaker, endpoint=False)
            self.assertEqual(speaker.pcm, bytearray())
            self.assertEqual(recording.queued_bytes, t.MAX_HOLD_BYTES)
        finally:
            await asyncio.wait_for(recording.finish(), 10)

    async def test_backlog_coalesces_up_to_the_whisper_window(self):
        recording = t.Recording(self.channel, "base")
        try:
            # Fill the queue past the point where coalescing starts.
            for _ in range(recording.COALESCE_AFTER - 1):
                recording.save_chunk(1, bytes(3840), endpoint=False)
            for _ in range(3):
                recording.save_chunk(1, bytes(recording.chunk_bytes), endpoint=False)
            latest = recording.pending[-1]
            self.assertEqual(len(latest.pcm), 3 * recording.chunk_bytes)
            # The merge window is the Whisper pass, not two chunks.
            self.assertGreater(len(latest.pcm), 2 * recording.chunk_bytes)
        finally:
            await asyncio.wait_for(recording.finish(), 10)


class WhisperBackendTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))

    def test_rocm_model_configures_miopen_user_db_before_loading_pipeline(self):
        os.environ.pop("MIOPEN_USER_DB_PATH", None)
        os.environ.pop("XDG_CONFIG_HOME", None)
        expected = str(Path.home() / ".config" / "miopen")
        transformers = Mock()

        def load_pipeline(*args, **kwargs):
            self.assertEqual(os.environ["MIOPEN_USER_DB_PATH"], expected)

        transformers.pipeline.side_effect = load_pipeline
        with patch.dict(sys.modules, {"transformers": transformers}):
            whisper_backend.whisper_load("tiny", whisper_backend.ROCM_DEVICE)
        transformers.pipeline.assert_called_once()

    def test_miopen_uses_xdg_config_unless_user_db_is_explicit(self):
        with TemporaryDirectory() as directory:
            os.environ.pop("MIOPEN_USER_DB_PATH", None)
            os.environ["XDG_CONFIG_HOME"] = directory
            whisper_backend._configure_miopen_user_db()
            self.assertEqual(os.environ["MIOPEN_USER_DB_PATH"], str(Path(directory) / "miopen"))

            custom_dir = str(Path(directory) / "custom")
            os.environ["MIOPEN_USER_DB_PATH"] = custom_dir
            whisper_backend._configure_miopen_user_db()
            self.assertEqual(os.environ["MIOPEN_USER_DB_PATH"], custom_dir)

    def test_cpu_threads_split_the_budget_across_streams(self):
        settings = replace(config.Settings(), whisper_workers=32, whisper_streams=8)
        with patch.object(config, "settings", settings):
            self.assertEqual(whisper_backend._cpu_threads(), 4)

    def test_cpu_threads_never_drop_below_one(self):
        settings = replace(config.Settings(), whisper_workers=4, whisper_streams=8)
        with patch.object(config, "settings", settings):
            self.assertEqual(whisper_backend._cpu_threads(), 1)

    def test_cpu_model_loads_quantized_with_bounded_threads(self):
        asr = whisper_backend.LocalWhisperASR.__new__(whisper_backend.LocalWhisperASR)
        asr.device = "cpu"
        with patch.object(whisper_backend, "WhisperModel") as model:
            asr.load_model("base")
        self.assertEqual(model.call_args.kwargs["compute_type"], "int8")
        self.assertEqual(model.call_args.kwargs["cpu_threads"], whisper_backend._cpu_threads())

    def test_windows_cuda_library_falls_back_to_wheel_dll(self):
        wheel = Path("nvidia/cudnn/bin/cudnn_ops64_9.dll")
        loader = Mock(side_effect=[OSError("missing"), Mock()])
        with patch.object(whisper_backend.sys, "platform", "win32"), \
             patch.object(whisper_backend, "_add_windows_dll_directory") as register, \
             patch.object(whisper_backend, "_wheel_library_path", return_value=wheel), \
             patch.object(whisper_backend.ctypes, "CDLL", loader):
            whisper_backend._load_cuda_library("cudnn_ops64_9.dll", "nvidia-cudnn-cu12")
        register.assert_called_once_with("nvidia-cudnn-cu12", "cudnn_ops64_9.dll")
        self.assertEqual(loader.call_args.args, (str(wheel),))

    def test_missing_cuda_library_reports_install_guidance(self):
        with patch.object(whisper_backend.sys, "platform", "win32"), \
             patch.object(whisper_backend, "_add_windows_dll_directory"), \
             patch.object(whisper_backend, "_wheel_library_path", return_value=None), \
             patch.object(whisper_backend.ctypes, "CDLL", side_effect=OSError("missing")):
            with self.assertRaisesRegex(
                whisper_backend.WhisperBackendError,
                "cudnn_ops64_9.dll.*--whisper-backend cpu",
            ):
                whisper_backend._load_cuda_library("cudnn_ops64_9.dll", "nvidia-cudnn-cu12")

    def test_windows_wheel_directory_is_registered_once(self):
        wheel = Path("nvidia/cudnn/bin/cudnn64_9.dll")
        add_directory = Mock()
        with patch.object(whisper_backend, "os", Mock(add_dll_directory=add_directory)), \
             patch.object(whisper_backend, "_wheel_library_path", return_value=wheel), \
             patch.dict(whisper_backend._windows_dll_directories, {}, clear=True):
            whisper_backend._add_windows_dll_directory("nvidia-cudnn-cu12", "cudnn64_9.dll")
            whisper_backend._add_windows_dll_directory("nvidia-cudnn-cu12", "cudnn_ops64_9.dll")
        add_directory.assert_called_once_with(str(wheel.parent))

    def test_streaming_pass_decodes_greedily(self):
        asr = whisper_backend.LocalWhisperASR.__new__(whisper_backend.LocalWhisperASR)
        asr.model = Mock()
        asr.model.transcribe.return_value = ([], None)
        asr.original_language = "en"
        asr.transcribe_kargs = {}
        whisper_backend.LocalWhisperASR.transcribe(
            asr, np.zeros(16000, dtype=np.float32), init_prompt="hi"
        )
        kwargs = asr.model.transcribe.call_args.kwargs
        self.assertEqual(kwargs["beam_size"], 1)
        self.assertTrue(kwargs["word_timestamps"])
        self.assertEqual(kwargs["language"], "en")

    def test_rocm_model_configures_miopen_log_level_for_unreadable_installed_db(self):
        os.environ.pop("MIOPEN_LOG_LEVEL", None)
        whisper_backend._configure_miopen_user_db()
        self.assertEqual(os.environ["MIOPEN_LOG_LEVEL"], "3")
        os.environ["MIOPEN_LOG_LEVEL"] = "1"
        whisper_backend._configure_miopen_user_db()
        self.assertEqual(os.environ["MIOPEN_LOG_LEVEL"], "1")

    def test_auto_selects_rocm_when_cuda_is_unavailable(self):
        settings = replace(config.Settings(), whisper_backend="auto")
        budget = Mock(device=whisper_backend.ROCM_DEVICE)
        with patch.object(config, "settings", settings), \
             patch.object(whisper_backend, "cuda_memory_budget", return_value=None), \
             patch.object(whisper_backend, "rocm_memory_budget", return_value=budget):
            self.assertIs(whisper_backend.gpu_memory_budget(), budget)
            self.assertEqual(t.stream_limit(budget), 1)

    def test_gpu_status_checks_both_backends_even_when_cpu_is_configured(self):
        settings = replace(config.Settings(), whisper_backend="cpu")
        torch = Mock(version=SimpleNamespace(hip="7.2"))
        torch.cuda.mem_get_info.return_value = (50, 100)
        torch.cuda.memory_stats.return_value = {}
        torch.cuda.get_device_name.return_value = "AMD Radeon"
        transformers = Mock()
        with patch.object(config, "settings", settings), \
             patch.object(whisper_backend.ctranslate2, "get_cuda_device_count", return_value=0), \
             patch.object(whisper_backend, "_check_rocm_kernels") as check, \
             patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            status = whisper_backend.gpu_status()
        self.assertIn("Configured backend: `cpu`", status)
        self.assertIn("CUDA (CTranslate2):** unavailable", status)
        self.assertIn("ROCm (PyTorch):** available — AMD Radeon", status)
        check.assert_called_once_with()
        transformers.pipeline.assert_not_called()

    def test_gpu_status_reports_rocm_kernel_crash(self):
        torch = Mock(version=SimpleNamespace(hip="7.2"))
        result = SimpleNamespace(returncode=-11, stderr="")
        with patch.object(whisper_backend.ctranslate2, "get_cuda_device_count", return_value=0), \
             patch.object(whisper_backend.subprocess, "run", return_value=result) as run, \
             patch.dict(sys.modules, {"torch": torch, "transformers": Mock()}):
            status = whisper_backend.gpu_status()
        self.assertIn("ROCm (PyTorch):** unavailable — ROCm FP16 test failed: process crashed (signal 11)", status)
        self.assertEqual(run.call_args.args[0][0], sys.executable)
        torch.cuda.mem_get_info.assert_not_called()

    def test_rocm_streaming_restores_word_timestamps_after_vad(self):
        transformers = Mock()
        with patch.dict(sys.modules, {"transformers": transformers}):
            asr = whisper_backend.whisper_load("tiny", whisper_backend.ROCM_DEVICE, language="auto")
        self.assertEqual(transformers.pipeline.call_args.kwargs["model"], "openai/whisper-tiny")
        self.assertEqual(transformers.pipeline.call_args.kwargs["device"], "cuda:0")
        self.assertEqual(transformers.pipeline.call_args.kwargs["dtype"], "float16")

        audio = np.zeros(48000, dtype=np.float32)
        asr.transcribe_kargs["vad_filter"] = True
        asr.model.return_value = [{"chunks": [{"timestamp": (1.25, 1.5), "text": " hello"}]}]
        speech = [{"start": 0, "end": 16000}, {"start": 32000, "end": 48000}]
        with patch.object(whisper_backend, "get_speech_timestamps", return_value=speech), \
             patch.dict(sys.modules, {"torch.utils.data": SimpleNamespace(Dataset=object)}):
            segments = asr.transcribe(audio, init_prompt="prior text")
        self.assertEqual(asr.ts_words(segments), [(2.25, 2.5, " hello")])
        self.assertEqual(asr.segments_end_ts(segments), [2.5])
        args, kwargs = asr.model.call_args
        self.assertEqual(len(args[0]), 1)
        self.assertEqual(args[0][0].size, 32000)
        self.assertIsNone(kwargs["generate_kwargs"]["language"])
        prompt_ids = asr.model.tokenizer.get_prompt_ids
        prompt_ids.assert_called_once_with("prior text", return_tensors="pt")
        prompt_ids.return_value.to.assert_called_once_with("cuda:0")
        self.assertEqual(kwargs["return_timestamps"], "word")

    def test_rocm_catalog_matches_faster_whisper_catalog(self):
        names = whisper_backend.faster_whisper_models()
        self.assertEqual(whisper_backend.available_models("cpu"), names)
        self.assertEqual(whisper_backend.available_models(whisper_backend.ROCM_DEVICE), names)

    def test_rocm_loads_distilled_checkpoints_with_usable_alignment_heads(self):
        for name, layers, heads in (
            ("distil-small.en", 4, [[6, 6]]),
            ("distil-medium.en", 2, None),
            ("distil-large-v2", 2, None),
            ("distil-large-v3", 2, [[1, 2]]),
            ("distil-large-v3.5", 2, [[1, 2]]),
        ):
            with self.subTest(model=name):
                generation = SimpleNamespace()
                if heads is not None:
                    generation.alignment_heads = heads
                model = SimpleNamespace(
                    generation_config=generation,
                    config=SimpleNamespace(decoder_layers=layers, decoder_attention_heads=8),
                )
                pipeline = Mock(return_value=SimpleNamespace(model=model))
                with patch.dict(sys.modules, {"transformers": SimpleNamespace(pipeline=pipeline)}):
                    asr = whisper_backend.whisper_load(name, whisper_backend.ROCM_DEVICE)
                self.assertEqual(pipeline.call_args.kwargs["model"], f"distil-whisper/{name}")
                self.assertEqual(pipeline.call_args.kwargs["device"], whisper_backend.TORCH_DEVICE)
                self.assertEqual(asr.english_only, name.endswith(".en"))
                expected = heads if name.startswith("distil-large-v3") else [[layers - 1, i] for i in range(8)]
                self.assertEqual(generation.alignment_heads, expected)

    def test_rocm_batches_matching_prompts_and_retries_smaller_after_oom(self):
        asr = object.__new__(whisper_backend.RocmWhisperASR)
        asr.english_only = False
        batches = []

        def inference(dataset, *, batch_size, generate_kwargs, **_):
            ids = [int(dataset[i][0]) for i in range(len(dataset))]
            batches.append((ids, generate_kwargs["language"]))
            self.assertEqual(batch_size, len(ids))
            if batch_size > 1:
                raise RuntimeError("GPU out of memory")
            return [{"chunks": [{"timestamp": (0.0, 0.5), "text": str(ids[0])}]}]

        asr.model = inference
        requests = [(np.array([i]), "", language, False) for i, language in enumerate(("en", "es", "en"))]
        with patch.dict(sys.modules, {"torch.utils.data": SimpleNamespace(Dataset=object)}):
            result = asr.transcribe_batch(requests)
        self.assertEqual(batches, [([0, 2], "en"), ([0], "en"), ([2], "en"), ([1], "es")])
        self.assertEqual(result, [[(0, 0.5, str(i))] for i in range(3)])


class LoggingTests(unittest.TestCase):
    def test_chunk_duration_info_log_is_filtered(self):
        from vcbot.whisper_backend import _SkipWhisperChunkLog

        chunk = logging.LogRecord(
            "faster_whisper", logging.INFO, __file__, 1,
            "Processing audio with duration %s", ("00:02.000",), None,
        )
        self.assertFalse(_SkipWhisperChunkLog().filter(chunk))
        other = logging.LogRecord(
            "faster_whisper", logging.INFO, __file__, 1,
            "Detected language %s with probability %.2f", ("en", 0.99), None,
        )
        self.assertTrue(_SkipWhisperChunkLog().filter(other))

    def test_whisper_generation_deprecation_warning_is_filtered(self):
        from vcbot.whisper_backend import _SkipWhisperGenerationWarning

        generation = logging.LogRecord(
            "transformers.generation.utils", logging.WARNING, __file__, 1,
            "Passing `generation_config` together with generation-related arguments="
            "({'begin_suppress_tokens', 'suppress_tokens'}) is deprecated", (), None,
        )
        self.assertFalse(_SkipWhisperGenerationWarning().filter(generation))
        unrelated = logging.LogRecord(
            "transformers.generation.utils", logging.WARNING, __file__, 1,
            "Some other transformers warning", (), None,
        )
        self.assertTrue(_SkipWhisperGenerationWarning().filter(unrelated))


if __name__ == "__main__":
    unittest.main()
