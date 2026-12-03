import io
import shlex
import struct
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vcbot import speech


def make_wav(samples, *, channels=1, rate=48000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


class SpeechTests(unittest.TestCase):
    def test_synthesis_sends_utf8_and_returns_limited_padded_stereo(self):
        result = SimpleNamespace(stdout=make_wav([20000, -20000]))
        with patch.object(speech, "_find_espeak", return_value="espeak-ng"), \
             patch.object(speech.subprocess, "run", return_value=result) as render:
            source = speech.synthesize_speech("café", "fr", speed=180, pitch=55, amplitude=200)
        command = render.call_args.args[0]
        self.assertEqual(command, ["espeak-ng", "--stdin", "--stdout", "-b", "1", "-v", "fr",
                                   "-a", str(speech.TTS_RENDER_AMPLITUDE), "-s", "180", "-p", "55"])
        self.assertEqual(render.call_args.kwargs["input"], "café".encode())
        frame = source.read()
        left, right, next_left, next_right = struct.unpack_from("<4h", frame)
        self.assertEqual((left, next_left), (right, next_right))
        self.assertGreater(left, 0)
        self.assertLess(next_left, 0)
        self.assertLessEqual(max(abs(left), abs(next_left)), speech.PCM_PEAK_LIMIT)
        self.assertEqual(frame[8:], bytes(speech.discord.opus.Encoder.FRAME_SIZE - 8))
        self.assertEqual(source.read(), b"")

    def test_invalid_synthesis_options_do_not_run_espeak(self):
        with patch.object(speech, "_find_espeak") as executable:
            for options in ({"speed": 451}, {"pitch": -1}, {"amplitude": 201}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    speech.synthesize_speech("hello", **options)
        executable.assert_not_called()

    def test_voice_list_parses_aliases_and_variants(self):
        voices = "header\n5 en-us M Voice file (en 2)\n5 fr M French fr\n"
        variants = "header\n5 variant M Whisper !v/whisper\n5 variant M Other unrelated\n"
        with patch.object(speech, "_find_espeak", return_value="espeak"), \
             patch.object(speech.subprocess, "run", side_effect=[
                 SimpleNamespace(stdout=voices), SimpleNamespace(stdout=variants),
             ]):
            self.assertEqual(speech.available_voices(), (["en", "en-us", "fr"], ["whisper"]))


class MediaTests(unittest.TestCase):
    def test_local_mono_wav_is_resampled_and_does_not_spawn_ffmpeg(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clip.wav"
            path.write_bytes(make_wav([1000, 3000], rate=24000))
            with patch.object(speech.shutil, "which", return_value=None):
                source = speech.load_audio_file(path)
        self.assertEqual(struct.unpack_from("<6h", source.read()), (1000, 1000, 2000, 2000, 3000, 3000))
        self.assertEqual(source.read(), b"")

    def test_local_stream_cleans_up_if_priming_fails(self):
        source = Mock()
        source.prime.side_effect = ValueError("no output")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp3"
            path.touch()
            with patch.object(speech.shutil, "which", return_value="ffmpeg"), \
                 patch.object(speech, "StreamPCMAudio", return_value=source), \
                 self.assertRaisesRegex(ValueError, "no output"):
                speech.load_audio_file(path)
        source.cleanup.assert_called_once_with()

    def test_stream_pcm_preserves_a_primed_partial_frame(self):
        with patch.object(speech.discord.FFmpegPCMAudio, "__init__", return_value=None):
            source = speech.StreamPCMAudio("clip")
        source._stdout = io.BytesIO(b"\x01\x02\x03\x04")
        source.prime()
        self.assertEqual(source.read(), b"\x01\x02\x03\x04" + bytes(speech.discord.opus.Encoder.FRAME_SIZE - 4))
        self.assertEqual(source.read(), b"")

    def test_url_validation_rejects_lookalike_hosts_and_non_http(self):
        self.assertTrue(speech.is_url_target("<https://youtu.be/video>"))
        self.assertFalse(speech.is_url_target("/music/local.ogg"))
        self.assertEqual(speech.normalize_stream_url(" <youtu.be/video> "), "https://youtu.be/video")
        for url in ("https://youtube.com.example.org/video", "ftp://youtube.com/video"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                speech.normalize_stream_url(url)

    def test_stream_resolves_playlist_entry_audio_and_forwards_headers(self):
        info = {"entries": [None, {"title": "Track", "requested_formats": [
            {"url": "https://cdn.example/video", "acodec": "none"},
            {"url": "https://cdn.example/audio", "acodec": "opus", "http_headers": {"User-Agent": "test agent"}},
        ]}]}
        with patch.object(speech.shutil, "which", return_value="ffmpeg"), \
             patch.object(speech.yt_dlp, "YoutubeDL") as ytdl, \
             patch.object(speech, "StreamPCMAudio") as stream:
            extract = ytdl.return_value.__enter__.return_value.extract_info
            extract.return_value = info
            self.assertIs(speech.load_audio_stream("youtu.be/video"), stream.return_value)
        extract.assert_called_once_with("https://youtu.be/video", download=False)
        self.assertEqual(stream.call_args.args, ("https://cdn.example/audio",))
        self.assertEqual(stream.call_args.kwargs["title"], "Track")
        self.assertEqual(shlex.split(stream.call_args.kwargs["before_options"])[:2],
                         ["-headers", "User-Agent: test agent\r\n"])
