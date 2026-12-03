import asyncio
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from textual import events
from textual.widgets import Input, Static

from vcbot import main
from vcbot.terminal import run_terminal
from vcbot.transcription import LevelWindow
from vcbot.tui import LiveConsole, OutputLog


class LiveConsoleTests(unittest.IsolatedAsyncioTestCase):
    async def test_quit_closes_the_live_client(self):
        bot = AsyncMock()
        gateway_started = asyncio.Event()

        async def start(token):
            gateway_started.set()
            await asyncio.Future()

        bot.start.side_effect = start
        bot.is_ready = Mock(return_value=False)
        bot.voice_clients = []
        dashboard = LiveConsole(bot, ">")

        async def run_dashboard():
            async with dashboard.run_test() as pilot:
                await gateway_started.wait()
                dashboard.query_one(Input).value = ":quit"
                await pilot.press("enter")
                self.assertFalse(dashboard.is_running)

        await asyncio.wait_for(run_terminal(bot, "token", ">", run_console=run_dashboard), timeout=5)
        bot.start.assert_awaited_once_with("token")
        bot.close.assert_awaited_once()

    async def test_dashboard_drains_cancelled_command_before_gateway_close(self):
        bot = AsyncMock()

        async def start(_):
            await asyncio.Future()

        bot.start.side_effect = start
        dashboard = LiveConsole(bot, ">")
        started = asyncio.Event()
        cleaned = asyncio.Event()

        async def command(_):
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                cleaned.set()

        async def run_app():
            dashboard.command_task = asyncio.create_task(command("join"))
            await started.wait()

        async def close():
            self.assertTrue(cleaned.is_set())

        bot.close.side_effect = close
        with patch.object(dashboard, "run_async", side_effect=run_app):
            await run_terminal(bot, "token", ">", run_console=dashboard.run_live)
        bot.close.assert_awaited_once()

    async def test_stop_is_available_while_record_is_pending(self):
        bot = Mock(voice_clients=[])
        bot.is_ready.return_value = False
        dashboard = LiveConsole(bot, ">")
        loading = asyncio.Event()
        stopped = asyncio.Event()

        async def execute(line):
            if line == "record base":
                loading.set()
                await stopped.wait()
            elif line == "stop":
                stopped.set()
            return True

        with patch.object(dashboard.commands, "execute", side_effect=execute):
            async with dashboard.run_test() as pilot:
                field = dashboard.query_one(Input)
                field.value = "record base"
                await pilot.press("enter")
                await asyncio.wait_for(loading.wait(), 2)
                field.value = "stop"
                await pilot.press("enter")
                await asyncio.wait_for(stopped.wait(), 2)
                await dashboard.command_task

    async def test_existing_command_invocation_and_live_transcript_output(self):
        bot = main.SelfBot(command_prefix=main.command_prefix, user_bot=True)
        await self.enterAsyncContext(bot)
        bot._connection.user = SimpleNamespace(id=1)
        bot._ready.set()
        bot.add_command(main.bot.get_command("ping").copy())
        with patch.object(bot.http, "send_message", new_callable=AsyncMock) as send:
            dashboard = LiveConsole(bot, main.COMMAND_PREFIX)
            async with dashboard.run_test() as pilot:
                dashboard.query_one(Input).value = "ping"
                await pilot.press("enter")
                dashboard.query_one(OutputLog).post_message(events.Print("Speaker: hello\n"))
                await pilot.pause()
                lines = "\n".join(line.text for line in dashboard.query_one(OutputLog).lines)
                self.assertIn("Pong", lines)
                self.assertIn("Speaker: hello", lines)
                send.assert_not_awaited()

    async def test_status_tracks_reconnects_and_reports_recording_health(self):
        voice = Mock()
        voice.channel = "General"
        voice.guild = None
        voice.is_connected.return_value = True
        voice.is_playing.return_value = True
        voice.is_paused.return_value = False
        voice.recording.audio_only = True
        voice.recording.health.return_value = ["**WAV writes:** 12.0s saved · OK"]
        voice.speakers = {1: object()}
        bot = Mock(voice_clients=[voice], latency=0.042)
        bot.is_ready.return_value = False
        dashboard = LiveConsole(bot, ">")
        ctx = SimpleNamespace(bot=bot, guild=None, channel=dashboard.commands.channel, author=bot.user)
        bot.voice_client = None
        with patch.object(dashboard.commands, "command_context", new=AsyncMock(return_value=ctx)):
            async with dashboard.run_test():
                gateway = dashboard.query_one("#gateway", Static)
                self.assertIn("reconnecting", str(gateway.content))
                bot.is_ready.return_value = True
                await dashboard.refresh_status()
                self.assertIn("42 ms", str(gateway.content))
                status = str(dashboard.query_one("#voice", Static).content)
                self.assertIn("General · Connected", status)
                self.assertIn("Playback: Playing", status)
                self.assertIn("WAV writes: 12.0s saved", status)

    async def test_status_renders_per_speaker_level_meters(self):
        voice = Mock()
        voice.channel = "General"
        voice.guild = None
        voice.is_connected.return_value = True
        voice.is_playing.return_value = True
        voice.is_paused.return_value = False
        voice.finishing = None
        voice.speakers = {7: object()}
        voice.level_snapshot.side_effect = lambda now: {7: LevelWindow(0.5, now, ())}
        recording = Mock()
        recording.audio_only = False
        recording.model_name = "base"
        recording.language = "en"
        recording.streams.device = "cpu"
        recording.health.return_value = []
        recording._speaker_name.return_value = "Alice"
        voice.recording = recording
        bot = Mock(voice_clients=[voice], latency=0.01)
        bot.is_ready.return_value = True
        dashboard = LiveConsole(bot, ">")
        ctx = SimpleNamespace(bot=bot, guild=None, channel=dashboard.commands.channel, author=bot.user)
        with patch.object(dashboard.commands, "command_context", new=AsyncMock(return_value=ctx)):
            async with dashboard.run_test():
                await dashboard.refresh_status()
                levels = str(dashboard.query_one("#levels", Static).content)
                self.assertIn("Alice (7)", levels)
                self.assertIn("50%", levels)
                self.assertIn("█", levels)
                voice.level_snapshot.side_effect = lambda now: {7: LevelWindow(1.0, now, ())}
                await dashboard.refresh_status()
                levels = str(dashboard.query_one("#levels", Static).content)
                self.assertIn("100%", levels)

    async def test_queue_shortcuts_route_through_existing_commands(self):
        voice = Mock()
        voice.is_paused.return_value = False
        voice.is_connected.return_value = True
        voice.recording = None
        voice.finishing = None
        bot = Mock(voice_clients=[voice])
        bot.is_ready.return_value = False
        dashboard = LiveConsole(bot, ">")
        ctx = SimpleNamespace(bot=bot, guild=None, channel=dashboard.commands.channel, author=bot.user)
        with (
            patch.object(dashboard.commands, "command_context", new=AsyncMock(return_value=ctx)),
            patch("vcbot.main.voice_in_context", return_value=voice),
            patch.object(dashboard.commands, "execute", new_callable=AsyncMock) as execute,
        ):
            async with dashboard.run_test():
                await dashboard.action_toggle_pause()
                await dashboard.command_task
                execute.assert_awaited_with("pause")
                voice.is_paused.return_value = True
                await dashboard.action_toggle_pause()
                await dashboard.command_task
                execute.assert_awaited_with("resume")
                await dashboard.action_skip_track()
                await dashboard.command_task
                execute.assert_awaited_with("skip")
                await dashboard.action_clear_queue()
                await dashboard.command_task
                execute.assert_awaited_with("queue clear")

    def test_output_log_makes_captured_streams_reject_fileno(self):
        # Textual's print capture gives sys.stdout/sys.stderr a fileno() that
        # returns -1. multiprocessing.resource_tracker then passes that -1 into
        # fork_exec, which fails and surfaces as the AutoModelForCTC traceback
        # during Whisper model loading. on_mount must replace it with one that
        # raises io.UnsupportedOperation instead.
        capture = Mock(fileno=Mock(return_value=-1))
        widget = OutputLog()
        with (
            patch.object(widget, "begin_capture_print") as begin_capture,
            patch("sys.stdout", capture),
            patch("sys.stderr", capture),
        ):
            widget.on_mount()
            begin_capture.assert_called_once_with()
            with self.assertRaises(io.UnsupportedOperation):
                sys.stdout.fileno()
            with self.assertRaises(io.UnsupportedOperation):
                sys.stderr.fileno()
