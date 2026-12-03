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

    def test_invalid_settings_are_rejected(self):
        for args in (
            ("--prefix", "two words"),
            ("--tts-speed", "79"),
            ("--tts-voice", "en/invalid"),
            ("--voice-timeout", "nan"),
            ("--whisper-backend", "gpu"),
            ("--whisper-vram-percent", "101"),
            ("--whisper-chunk-seconds", "0"),
        ):
            with self.subTest(args=args), redirect_stderr(io.StringIO()) as output, \
                 self.assertRaises(SystemExit) as error:
                self.parse("--token", "example-token", *args)
            self.assertEqual(error.exception.code, 2)
            self.assertIn(args[0], output.getvalue())

    def test_missing_token_is_reported(self):
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
            self.parse()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("set DISCORD_USER_TOKEN", output.getvalue())
