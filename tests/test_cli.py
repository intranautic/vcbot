import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from types import ModuleType
from unittest.mock import Mock, patch

from vcbot import __version__, cli, config


class CliTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def mock_application(self):
        app = ModuleType("vcbot.main")
        app.run = Mock(return_value=0)
        backend = ModuleType("vcbot.whisper_backend")
        backend.available_models = Mock(return_value=["tiny"])
        self.enterContext(patch.dict(sys.modules, {app.__name__: app, backend.__name__: backend}))
        self.enterContext(patch.object(config, "settings", config.Settings()))
        return app.run

    def test_module_help_and_version_do_not_import_application(self):
        for flag, text in (("--help", "--whisper-backend"), ("--version", f"vcbot {__version__}")):
            with self.subTest(flag=flag):
                result = subprocess.run(
                    [sys.executable, "-m", "vcbot", flag], capture_output=True, text=True, timeout=15, check=True,
                )
                self.assertIn(text, result.stdout)
        with patch.dict(sys.modules, {"vcbot.main": None, "vcbot.whisper_backend": None}), \
             patch("sys.stdout", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
            cli.main(["--help"])
        self.assertEqual(error.exception.code, 0)

    def test_valid_configuration_is_published_before_launch(self):
        run = self.mock_application()
        self.assertEqual(cli.main(["--token", "test-token", "--whisper-model", "Tiny"]), 0)
        self.assertEqual(config.settings.whisper_model, "tiny")
        run.assert_called_once_with("test-token")

    def test_unavailable_model_does_not_launch(self):
        run = self.mock_application()
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
            cli.main(["--token", "test-token", "--whisper-model", "missing"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--whisper-model must be one of: tiny", output.getvalue())
        run.assert_not_called()

    def test_interactive_requires_a_terminal(self):
        run = self.mock_application()
        with patch("sys.stdin.isatty", return_value=False), redirect_stderr(io.StringIO()) as output, \
             self.assertRaises(SystemExit) as error:
            cli.main(["--token", "test-token", "--interactive"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("--interactive requires a terminal", output.getvalue())
        run.assert_not_called()

    def test_interactive_is_enabled_for_terminal_launch(self):
        run = self.mock_application()
        with patch("sys.stdin.isatty", return_value=True), patch("sys.stdout.isatty", return_value=True):
            cli.main(["--token", "test-token", "--whisper-model", "tiny", "--interactive"])
        self.assertTrue(config.settings.interactive)
        run.assert_called_once_with("test-token")

    def test_tui_requires_a_terminal_and_is_exclusive_with_interactive(self):
        run = self.mock_application()
        for flags, message in (
            (["--tui"], "--tui requires a terminal"),
            (["--interactive", "--tui"], "not allowed with argument --interactive"),
        ):
            with self.subTest(flags=flags), patch("sys.stdin.isatty", return_value=False), \
                 redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit):
                cli.main(["--token", "test-token", *flags])
            self.assertIn(message, output.getvalue())
        run.assert_not_called()
