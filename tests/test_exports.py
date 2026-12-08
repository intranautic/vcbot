import errno
import json
import math
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from vcbot.exports import (
    export_text,
    group_words,
    iter_audio_blocks,
    iter_capture_blocks,
    parse_offset,
    parse_retranscribe,
    read_markers,
    read_timeline,
    retranscribe_session,
    write_export,
    write_speakers,
)


def write_wav(path, seconds=1.0, channels=2, rate=48000, frequency=220.0):
    frames = int(seconds * rate)
    time = np.arange(frames) / rate
    tone = (np.sin(2 * math.pi * frequency * time) * 12000).astype("<i2")
    if channels == 2:
        samples = np.repeat(tone, 2)
    else:
        samples = tone
    with wave.open(str(path), "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.directory = self.root / "20260101T000000Z-17-abc"
        self.directory.mkdir()
        (self.directory / "segments.jsonl").write_text("\n".join(json.dumps(segment) for segment in (
            {"start": 1.25, "end": 2.5, "speaker": 3, "name": "Ada", "text": "Hello there."},
            {"start": 3.0, "end": 4.0, "speaker": 4, "name": "Bob", "text": "Hi!"},
        )) + "\n", encoding="utf-8")
        (self.directory / "markers.jsonl").write_text(
            json.dumps({"time": 2.0, "kind": "mark", "label": "intro"}) + "\n",
            encoding="utf-8",
        )

    def test_srt_vtt_and_json_share_timestamps_and_markers(self):
        srt_name, srt = export_text(self.directory, "srt")
        self.assertEqual(srt_name, "transcript.srt")
        self.assertIn("00:00:01,250 --> 00:00:02,500", srt)
        self.assertIn("Ada: Hello there.", srt)
        self.assertIn("00:00:02,000 --> 00:00:02,500", srt)
        self.assertIn("[mark] intro", srt)
        self.assertIn("2\n00:00:02,000", srt)

        vtt_name, vtt = export_text(self.directory, "vtt", session_id=self.directory.name)
        self.assertEqual(vtt_name, "transcript.vtt")
        self.assertTrue(vtt.startswith("WEBVTT"))
        self.assertIn("00:00:01.250 --> 00:00:02.500", vtt)
        self.assertIn(f"NOTE session {self.directory.name}", vtt)

        json_name, payload = export_text(self.directory, "json")
        self.assertEqual(json_name, "transcript.json")
        data = json.loads(payload)
        self.assertEqual(data["segments"][0]["name"], "Ada")
        self.assertEqual(data["markers"][0]["label"], "intro")

    def test_invalid_export_format_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "srt, vtt, or json"):
            export_text(self.directory, "txt")

    def test_failed_export_replace_preserves_previous_file_and_cleans_up(self):
        path = write_export(self.directory)
        before = path.read_bytes()
        files = set(self.directory.iterdir())
        with patch.object(Path, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"):
                write_export(self.directory)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(set(self.directory.iterdir()), files)

    def test_nonfinite_timestamps_do_not_break_exports(self):
        with (self.directory / "segments.jsonl").open("a", encoding="utf-8") as file:
            file.write('{"start": Infinity, "end": 1, "text": "bad start"}\n')
            file.write('{"start": 5, "end": NaN, "text": "bad end"}\n')
        with (self.directory / "markers.jsonl").open("a", encoding="utf-8") as file:
            file.write('{"time": Infinity, "label": "bad marker"}\n')
        for fmt in ("srt", "vtt"):
            _, text = export_text(self.directory, fmt)
            self.assertIn("Hello there.", text)
            self.assertNotIn("bad", text)
        _, text = export_text(self.directory, "json")
        self.assertNotRegex(text, r"\b(NaN|Infinity)\b")
        payload = json.loads(text)
        self.assertEqual(payload["markers"][0]["label"], "intro")
        self.assertEqual(payload["segments"][-1]["end"], 5)

    def test_malformed_segments_are_skipped_and_empty_exports_are_rejected(self):
        (self.directory / "segments.jsonl").write_text(
            '{"start": null, "end": 2.0, "text": "broken"}\n'
            '{"start": "soon", "end": 3.0, "text": "also broken"}\n',
            encoding="utf-8",
        )
        _name, payload = export_text(self.directory, "json")
        self.assertEqual(json.loads(payload)["segments"], [])
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            export_text(empty, "srt")

    def test_gap_markers_stay_out_of_subtitles(self):
        (self.directory / "markers.jsonl").write_text(
            json.dumps({"time": 2.0, "kind": "gap", "label": "9 packet(s) missing"}) + "\n",
            encoding="utf-8",
        )
        _name, srt = export_text(self.directory, "srt")
        self.assertNotIn("packet(s) missing", srt)
        _name, payload = export_text(self.directory, "json")
        self.assertEqual(json.loads(payload)["markers"][0]["kind"], "gap")

    def test_iter_audio_blocks_seeks_to_requested_range(self):
        write_wav(self.directory / "9.wav", 10.0)
        with patch.object(wave.Wave_read, "readframes", autospec=True, side_effect=wave.Wave_read.readframes) as read:
            blocks = list(iter_audio_blocks(self.directory, 9, start=8.0, end=8.1, block_seconds=30.0))
        self.assertEqual([call.args[1] for call in read.call_args_list], [4800])
        self.assertEqual(len(blocks), 1)
        self.assertAlmostEqual(blocks[0][0], 8.0, places=2)
        self.assertEqual(len(blocks[0][1]), 1600)

    def test_retranscribe_failure_leaves_no_variant(self):
        write_wav(self.directory / "7.wav", 1.0)
        session = SimpleNamespace(directory=self.directory)
        with patch("vcbot.transcription.get_stream_pool") as pool, \
                patch("vcbot.exports.get_speech_timestamps", return_value=[{"start": 0, "end": 1}]):
            pool.return_value.run.side_effect = RuntimeError("model exploded")
            with self.assertRaises(RuntimeError):
                retranscribe_session(session, model="base")
        pool.return_value.evict.assert_called_once_with("base")
        variants = self.directory / "retranscriptions"
        self.assertFalse(variants.exists() and any(variants.iterdir()))

    def test_parse_offset_rejects_invalid_clock_values(self):
        for value in ("1:99", "99:99", "1:60:00", "9" * 400):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_offset(value)

    def test_group_words_breaks_on_punctuation_and_gaps(self):
        groups = group_words([
            (0.0, 0.2, " Hello"),
            (0.2, 0.4, " world."),
            (0.5, 0.7, " Next"),
            (3.0, 3.2, " later"),
        ])
        self.assertEqual([group["text"] for group in groups], ["Hello world.", "Next", "later"])

    def test_parse_offset_formats(self):
        self.assertEqual(parse_offset("12"), 12.0)
        self.assertEqual(parse_offset("1:02"), 62.0)
        self.assertEqual(parse_offset("1:02:03.5"), 3723.5)
        with self.assertRaises(ValueError):
            parse_offset("1:2:3:4")
        with self.assertRaises(ValueError):
            parse_offset("soon")

    def test_iter_audio_blocks_reads_rotated_parts_and_time_range(self):
        write_wav(self.directory / "3.wav", 1.0)
        write_wav(self.directory / "3.part0002.wav", 1.0)
        full = [(offset, audio.size) for offset, audio in iter_audio_blocks(self.directory, 3, block_seconds=30)]
        self.assertEqual(len(full), 1)
        self.assertEqual(full[0][0], 0.0)
        self.assertAlmostEqual(full[0][1] / 16000, 2.0, places=1)
        clipped = [audio.size for _, audio in iter_audio_blocks(
            self.directory, 3, start=0.5, end=1.5, block_seconds=30,
        )]
        self.assertEqual(len(clipped), 1)
        self.assertAlmostEqual(clipped[0] / 16000, 1.0, places=1)

    def test_rotated_parts_keep_block_sizes_bounded(self):
        write_wav(self.directory / "3.wav", 0.75)
        write_wav(self.directory / "3.part0002.wav", 0.75)
        blocks = list(iter_audio_blocks(self.directory, 3, block_seconds=1))
        self.assertEqual([(offset, audio.size) for offset, audio in blocks], [(0, 16000), (1, 8000)])
        with self.assertRaisesRegex(ValueError, "WAV format changes"):
            write_wav(self.directory / "3.part0002.wav", 0.75, channels=1)
            list(iter_audio_blocks(self.directory, 3))

    def test_truncated_wav_is_rejected_instead_of_shifting_later_audio(self):
        path = self.directory / "3.wav"
        write_wav(path, 0.5)
        path.write_bytes(path.read_bytes()[:-4])
        with self.assertRaisesRegex(ValueError, "Truncated WAV"):
            list(iter_audio_blocks(self.directory, 3))

    def test_capture_blocks_join_only_when_both_clocks_are_contiguous(self):
        write_wav(self.directory / "3.wav", 2)
        timeline = {3: [(0, 10, 0.5), (0.5, 10.5, 0.5), (1, 12, 0.5), (1.75, 12.5, 0.25)]}
        blocks = list(iter_capture_blocks(self.directory, 3, 10.25, 12.625, timeline=timeline))
        self.assertEqual([(offset, audio.size) for offset, audio in blocks],
                         [(10.25, 12000), (12, 8000), (12.5, 2000)])

    def test_retranscribe_retries_if_another_run_publishes_first(self):
        write_wav(self.directory / "3.wav", 1)
        rename = Path.rename

        def publish(path, target):
            if not target.name.endswith("-2"):
                target.mkdir()
                (target / "request.json").write_text("other run", encoding="utf-8")
                raise OSError(errno.ENOTEMPTY, "destination already exists")
            return rename(path, target)

        with patch("vcbot.transcription.get_stream_pool"), \
                patch("vcbot.exports.get_speech_timestamps", return_value=[]), \
                patch.object(Path, "rename", autospec=True, side_effect=publish):
            result = retranscribe_session(SimpleNamespace(directory=self.directory), model="base")
        self.assertTrue(result.tag.endswith("-2"))
        other = result.directory.with_name(result.tag.removesuffix("-2"))
        self.assertEqual((other / "request.json").read_text(encoding="utf-8"), "other run")

    def test_retranscribe_session_writes_timestamped_variant(self):
        write_wav(self.directory / "3.wav", 1.0, channels=1)
        write_speakers(self.directory, {3: "Ada"})
        word = SimpleNamespace(start=0.1, end=0.4, word=" hello")
        asr = SimpleNamespace(original_language="en", transcribe=lambda audio: [
            SimpleNamespace(words=[word]),
        ])
        pool = SimpleNamespace(run=lambda model, operation, *args, **kwargs: operation(asr, *args, **kwargs))
        session = SimpleNamespace(directory=self.directory)
        with patch("vcbot.transcription.get_stream_pool", return_value=pool), \
                patch("vcbot.exports.get_speech_timestamps", return_value=[{"start": 0, "end": 1}]):
            result = retranscribe_session(session, model="base", language="en", speaker=3)
        self.assertEqual(result.segments, 1)
        self.assertTrue(result.directory.is_dir())
        self.assertEqual(result.directory.parent.name, "retranscriptions")
        request = json.loads((result.directory / "request.json").read_text())
        self.assertEqual(request["model"], "base")
        self.assertEqual(request["speaker"], 3)
        self.assertIn("Ada (3): hello", (result.directory / "transcript.txt").read_text())
        segments = json.loads((result.directory / "segments.jsonl").read_text())
        self.assertAlmostEqual(segments["start"], 0.1, places=2)
        self.assertEqual(segments["name"], "Ada")
        markers = read_markers(result.directory)
        self.assertEqual(markers[-1]["kind"], "retranscription")
        self.assertEqual(asr.original_language, "en")

    def test_retranscribe_reuses_timeline_for_multiple_speakers(self):
        for speaker in (3, 4):
            write_wav(self.directory / f"{speaker}.wav", 1.0, channels=1)
        (self.directory / "timeline.jsonl").write_text(
            "".join(json.dumps({"speaker": speaker, "wav": 0, "capture": speaker, "duration": 1}) + "\n"
                    for speaker in (3, 4)), encoding="utf-8",
        )
        asr = SimpleNamespace(original_language=None, transcribe=lambda audio: [(0.1, 0.4, " hello")])
        pool = SimpleNamespace(run=lambda model, operation, *args: operation(asr, *args))
        with patch("vcbot.transcription.get_stream_pool", return_value=pool), \
                patch("vcbot.exports.get_speech_timestamps", return_value=True), \
                patch("vcbot.exports.read_timeline", wraps=read_timeline) as load:
            result = retranscribe_session(SimpleNamespace(directory=self.directory), model="base")
        load.assert_called_once_with(self.directory)
        segments = [
            json.loads(line) for line in (result.directory / "segments.jsonl").read_text().splitlines()
        ]
        self.assertEqual([(segment["speaker"], segment["start"]) for segment in segments], [(3, 3.1), (4, 4.1)])

    def test_retranscribe_leases_per_block_and_evicts_the_model(self):
        write_wav(self.directory / "3.wav", 1.0, channels=1)
        write_speakers(self.directory, {3: "Ada"})
        word = SimpleNamespace(start=0.0, end=0.4, word=" hello")
        asr = SimpleNamespace(original_language="en", transcribe=lambda audio: [
            SimpleNamespace(words=[word]),
        ])
        runs = []
        evicted = []

        class Pool:
            def run(self, model, operation, *args):
                runs.append(model)
                return operation(asr, *args)

            def evict(self, model):
                evicted.append(model)

        blocks = [
            (0.0, np.ones(16000, dtype=np.float32)),
            (30.0, np.ones(16000, dtype=np.float32)),
        ]
        with patch("vcbot.transcription.get_stream_pool", return_value=Pool()), \
                patch("vcbot.exports.iter_capture_blocks", return_value=blocks), \
                patch("vcbot.exports.get_speech_timestamps", return_value=[{"start": 0, "end": 1}]):
            retranscribe_session(
                SimpleNamespace(directory=self.directory), model="base", language="en", speaker=3,
            )
        self.assertEqual(runs, ["base", "base"])
        self.assertEqual(evicted, ["base"])

    def test_retranscribe_rejects_unknown_speaker_and_empty_archive(self):
        session = SimpleNamespace(directory=self.directory)
        with self.assertRaisesRegex(ValueError, "No WAV track found"):
            retranscribe_session(session, model="base", speaker=99)
        with self.assertRaisesRegex(ValueError, "no speaker WAV"):
            retranscribe_session(session, model="base")

    def test_iter_capture_blocks_maps_capture_time_to_wav_time(self):
        write_wav(self.directory / "3.wav", 1.0, channels=1)
        (self.directory / "timeline.jsonl").write_text(
            json.dumps({"speaker": 3, "wav": 0.0, "capture": 10.0, "duration": 1.0}) + "\n",
            encoding="utf-8",
        )
        blocks = list(iter_capture_blocks(self.directory, 3, 10.25, 10.75))
        self.assertEqual(len(blocks), 1)
        offset, audio = blocks[0]
        self.assertAlmostEqual(offset, 10.25, places=2)
        self.assertGreater(len(audio) / 16000, 0.4)
        self.assertLess(len(audio) / 16000, 0.6)

    def test_retranscribe_offsets_words_to_capture_time(self):
        write_wav(self.directory / "3.wav", 1.0, channels=1)
        (self.directory / "timeline.jsonl").write_text(
            json.dumps({"speaker": 3, "wav": 0.0, "capture": 10.0, "duration": 1.0}) + "\n",
            encoding="utf-8",
        )
        write_speakers(self.directory, {3: "Ada"})
        word = SimpleNamespace(start=0.1, end=0.4, word=" hello")
        asr = SimpleNamespace(original_language="en", transcribe=lambda audio: [
            SimpleNamespace(words=[word]),
        ])
        pool = SimpleNamespace(run=lambda model, operation, *args, **kwargs: operation(asr, *args, **kwargs))
        with patch("vcbot.transcription.get_stream_pool", return_value=pool), \
                patch("vcbot.exports.get_speech_timestamps", return_value=[{"start": 0, "end": 1}]):
            result = retranscribe_session(
                SimpleNamespace(directory=self.directory), model="base", language="en", speaker=3,
                start=10.0, end=10.5,
            )
        segment = json.loads((result.directory / "segments.jsonl").read_text())
        self.assertAlmostEqual(segment["start"], 10.1, places=2)

    def test_parse_retranscribe_defaults_and_range(self):
        options = parse_retranscribe(
            ["20260101T000000Z-17-abc", "--model", "small", "--language", "fr",
             "--speaker", "3", "--from", "1:00", "--to", "2:30"],
            "base",
        )
        self.assertEqual(options["session"], "20260101T000000Z-17-abc")
        self.assertEqual(options["model"], "small")
        self.assertEqual(options["language"], "fr")
        self.assertEqual(options["speaker"], 3)
        self.assertEqual(options["start"], 60.0)
        self.assertEqual(options["end"], 150.0)
        self.assertEqual(parse_retranscribe([], "base")["model"], "base")
        with self.assertRaises(ValueError):
            parse_retranscribe(["--speaker", "nope"], "base")


if __name__ == "__main__":
    unittest.main()
