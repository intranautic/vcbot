import io
import os
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from vcbot import config


class StartupSettingsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def parse(self, *args):
        return config.parse_startup(config.argument_parser(), args)

    def test_defaults_and_recordings_directory(self):
        token, settings = self.parse("--token", " example-token ")
        self.assertEqual(token, "example-token")
        self.assertEqual(settings.prefix, ">")
        self.assertEqual(settings.whisper_backend, "auto")
        self.assertFalse(settings.whisper_vad)
        self.assertIsNone(settings.whisper_buffer_seconds)
        self.assertEqual(settings.whisper_push_ratio, 2)
        self.assertEqual(settings.whisper_chunk_seconds, 2)
        self.assertFalse(settings.preload_model)
        self.assertIsNone(settings.whisper_idle_seconds)
        self.assertEqual(settings.recordings_dir, Path.cwd() / "recordings")

    def test_cli_overrides_environment_and_aliases_are_normalized(self):
        os.environ.update({
            "DISCORD_USER_TOKEN": "env-token",
            "SELFBOT_PREFIX": "!",
            "SELFBOT_DEBUG": "1",
            "WHISPER_BACKEND": "cpu",
            "WHISPER_VAD": "1",
            "WHISPER_WORKERS": "3",
        })
        token, settings = self.parse(
            "--prefix", "?", "--whisper-device", " ROCM ", "--no-whisper-vad", "--no-debug",
        )
        self.assertEqual(token, "env-token")
        self.assertEqual(settings.prefix, "?")
        self.assertEqual(settings.whisper_backend, "rocm")
        self.assertEqual(settings.whisper_workers, 3)
        self.assertFalse(settings.whisper_vad)
        self.assertFalse(settings.debug)

    def test_buffer_and_push_ratio_come_from_cli_or_environment(self):
        os.environ.update({
            "WHISPER_BUFFER_SECONDS": "3.5",
            "WHISPER_PUSH_RATIO": "3",
        })
        _, settings = self.parse("--token", "example-token")
        self.assertEqual(settings.whisper_buffer_seconds, 3.5)
        self.assertEqual(settings.whisper_push_ratio, 3)
        _, settings = self.parse(
            "--token", "example-token",
            "--whisper-buffer-seconds", "1.5",
            "--whisper-push-ratio", "4",
        )
        self.assertEqual(settings.whisper_buffer_seconds, 1.5)
        self.assertEqual(settings.whisper_push_ratio, 4)

    def test_model_preload_and_idle_eviction_come_from_cli_or_environment(self):
        os.environ.update({
            "WHISPER_PRELOAD_MODEL": "1",
            "WHISPER_IDLE_SECONDS": "30",
        })
        _, settings = self.parse("--token", "example-token")
        self.assertTrue(settings.preload_model)
        self.assertEqual(settings.whisper_idle_seconds, 30)
        _, settings = self.parse(
            "--token", "example-token",
            "--no-preload-model", "--whisper-idle-seconds", "12.5",
        )
        self.assertFalse(settings.preload_model)
        self.assertEqual(settings.whisper_idle_seconds, 12.5)

    def test_invalid_settings_are_rejected(self):
        for args in (
            ("--prefix", "two words"),
            ("--tts-speed", "79"),
            ("--tts-voice", "en/invalid"),
            ("--voice-timeout", "nan"),
            ("--whisper-backend", "gpu"),
            ("--whisper-vram-percent", "101"),
            ("--whisper-chunk-seconds", "0"),
            ("--whisper-buffer-seconds", "0"),
            ("--whisper-push-ratio", "0.5"),
            ("--whisper-idle-seconds", "0"),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as output, \
                 self.assertRaises(SystemExit) as error:
                self.parse("--token", "example-token", *args)
            self.assertEqual(error.exception.code, 2)
            self.assertIn(args[0], output.getvalue())

    def test_invalid_idle_environment_value_is_rejected(self):
        os.environ["WHISPER_IDLE_SECONDS"] = "never"
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
            self.parse("--token", "example-token")
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--whisper-idle-seconds", output.getvalue())

    def test_missing_token_is_reported(self):
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
            self.parse()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("set DISCORD_USER_TOKEN", output.getvalue())
