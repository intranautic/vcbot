import asyncio
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import discord
from textual import events
from textual.widgets import Input, Static, Tree

from vcbot import main
from vcbot.destinations import explorer_voice_channels
from vcbot.terminal import run_terminal
from vcbot.transcription import LevelWindow
from vcbot.tui import LiveConsole, OutputLog


class LiveConsoleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        state_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, XDG_STATE_HOME=state_dir))

    async def test_explorer_previews_a_join_by_id_without_connecting(self):
        channel = Mock(id=30, category_id=20, user_limit=0)
        channel.name = "[red]Lounge"
        guild = SimpleNamespace(id=10, name="Server", me=object(), voice_channels=[channel],
                                categories=[SimpleNamespace(id=20, name="Voice")])
        bot = Mock(voice_clients=[], guilds=[guild], latency=0)
        bot.get_guild.return_value = guild
        app = LiveConsole(bot, ">")
        with patch.object(app, "refresh_status"):
            async with app.run_test() as pilot:
                self.assertTrue(app.query(Tree))
                tree = app.query_one(Tree)
                tree.focus()
                await pilot.press("home", "enter", "down", "enter", "down", "enter", "down")
                self.assertEqual(tree.cursor_node.label.plain, channel.name)
                await pilot.press("enter")
                field = app.query_one(Input)
                self.assertTrue(field.has_focus)
                self.assertEqual(field.value, "join /guilds/10/20/30")
                self.assertIs(await app.commands.tree.resolve_join(field.value[5:]), channel)
                self.assertIsNone(app.command_task)
                await pilot.press("f5")
                self.assertFalse(tree.display)

    async def test_explorer_lists_locked_full_and_stage_channels(self):
        permissions = SimpleNamespace(view_channel=True, connect=True, move_members=False)
        no_access = SimpleNamespace(view_channel=False, connect=True, move_members=False)
        normal = Mock(id=30, category_id=20, user_limit=0, members=[])
        normal.name = "Normal"
        normal.permissions_for.return_value = permissions
        hidden = Mock(id=31, category_id=20, user_limit=0, members=[])
        hidden.name = "Hidden Voice"
        hidden.permissions_for.return_value = no_access
        full = Mock(id=32, category_id=20, user_limit=1, members=[object()])
        full.name = "Full Voice"
        full.permissions_for.return_value = permissions
        stage = SimpleNamespace(
            id=33, category_id=20, user_limit=0, name="Stage", members=[],
            type=discord.ChannelType.stage_voice,
            permissions_for=lambda member: permissions,
        )
        guild = SimpleNamespace(
            id=10, name="Server", me=object(),
            voice_channels=[normal, hidden, full], stage_channels=[stage],
            categories=[SimpleNamespace(id=20, name="Voice")],
        )
        bot = Mock(voice_clients=[], guilds=[guild], latency=0)
        bot.get_guild.return_value = guild
        app = LiveConsole(bot, ">")
        with patch.object(app, "refresh_status"):
            async with app.run_test() as pilot:
                tree = app.query_one(Tree)
                tree.focus()
                await pilot.press("home", "enter", "down", "enter", "down", "enter", "down")
                await pilot.pause()
                self.assertEqual(tree.cursor_node.label.plain, "Full Voice [full]")
                await pilot.press("down")
                self.assertEqual(tree.cursor_node.label.plain, "Hidden Voice [no access]")
                await pilot.press("enter")
                self.assertEqual(app.query_one(Input).value, "join /guilds/10/20/31")
                tree.focus()
                await pilot.press("down")
                self.assertEqual(tree.cursor_node.label.plain, "Normal")
                await pilot.press("down")
                self.assertEqual(tree.cursor_node.label.plain, "Stage [stage]")
        orphaned_stage = SimpleNamespace(id=33, type=discord.ChannelType.stage_voice)
        orphaned = SimpleNamespace(
            me=None, voice_channels=[normal], stage_channels=[orphaned_stage],
        )
        listed = list(explorer_voice_channels(orphaned))
        self.assertEqual([(channel.id, status) for channel, status in listed], [(30, None), (33, "stage")])

    async def test_explorer_sorts_channels_by_population(self):
        channels = []
        for channel_id, (name, population) in enumerate(
            [("Alpha", 0), ("Bravo", 2), ("Charlie", 1), ("Delta", 2)], start=30,
        ):
            channel = Mock(id=channel_id, category_id=20, user_limit=0, members=[object()] * population)
            channel.name = name
            channels.append(channel)
        guild = SimpleNamespace(
            id=10, name="Server", me=object(), voice_channels=channels,
            categories=[SimpleNamespace(id=20, name="Voice")],
        )
        bot = Mock(voice_clients=[], guilds=[guild], latency=0)
        bot.get_guild.return_value = guild
        app = LiveConsole(bot, ">")
        with patch.object(app, "refresh_status"):
            async with app.run_test() as pilot:
                tree = app.query_one(Tree)
                tree.focus()
                await pilot.press("home", "enter", "down", "enter", "down", "enter", "down")
                await pilot.pause()
                labels = []
                for _ in channels:
                    labels.append(tree.cursor_node.label.plain)
                    await pilot.press("down")
                self.assertEqual(labels, ["Bravo", "Delta", "Charlie", "Alpha"])

    async def test_explorer_and_dashboard_layout_can_be_resized(self):
        channel = Mock(id=30, category_id=None, user_limit=0)
        channel.name = "General"
        guild = SimpleNamespace(
            id=10, name="Server", me=object(), voice_channels=[channel],
            stage_channels=[], categories=[],
        )
        bot = Mock(voice_clients=[], guilds=[guild], latency=0)
        bot.get_guild.return_value = guild
        app = LiveConsole(bot, ">")
        with patch.object(app, "refresh_status"):
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                tree = app.query_one("#explorer")
                dashboard = app.query_one("#dashboard")
                handle = app.query_one("#explorer-handle")
                initial_width = tree.size.width
                initial_height = dashboard.size.height
                self.assertGreater(initial_height, 3)

                tree.focus()
                await pilot.press("ctrl+right")
                await pilot.pause()
                self.assertGreater(tree.size.width, initial_width)
                for _ in range(4):
                    await pilot.press("ctrl+right")
                await pilot.pause()
                self.assertGreater(tree.size.width, 42)

                await pilot.press("ctrl+down")
                await pilot.pause()
                self.assertGreater(dashboard.size.height, initial_height)
                await pilot.press("ctrl+up")
                await pilot.pause()
                self.assertEqual(dashboard.size.height, initial_height)

                before_drag = tree.size.width
                stop = lambda: None
                handle.on_mouse_down(SimpleNamespace(button=1, screen_x=10, screen_y=0, stop=stop))
                handle.on_mouse_move(SimpleNamespace(screen_x=14, screen_y=0, stop=stop))
                handle.on_mouse_up(SimpleNamespace(screen_x=14, screen_y=0, stop=stop))
                await pilot.pause()
                self.assertGreater(tree.size.width, before_drag)

                before_resize = tree.size.width
                await pilot.resize_terminal(160, 40)
                await pilot.pause()
                await pilot.pause()
                self.assertGreater(tree.size.width, before_resize)

                await pilot.press("f5")
                await pilot.pause()
                self.assertFalse(tree.display)
                self.assertFalse(handle.display)

    async def test_explorer_loads_dms_on_demand_and_retries_on_reopen(self):
        dm = Mock(spec=discord.DMChannel, id=42, recipient=SimpleNamespace(display_name="Sam"))
        bot = Mock(voice_clients=[], latency=0)
        error = discord.HTTPException(Mock(status=500, reason="error"), "error")
        bot.fetch_private_channels = AsyncMock(side_effect=[error, [dm]])
        app = LiveConsole(bot, ">")
        with patch.object(app, "refresh_status"):
            async with app.run_test() as pilot:
                bot.fetch_private_channels.assert_not_awaited()
                self.assertTrue(app.query(Tree))
                tree = app.query_one(Tree)
                tree.focus()
                await pilot.press("end", "enter")
                self.assertIn("could not list", tree.cursor_node.children[0].label.plain)
                await pilot.press("enter", "enter", "down", "enter")
                self.assertEqual(app.query_one(Input).value, "join /dms/42")
                self.assertIs(await app.commands.tree.resolve_join("/dms/42"), dm)

    async def test_history_persists_and_restores_the_current_draft(self):
        bot = Mock(voice_clients=[])
        bot.is_ready.return_value = False
        first = LiveConsole(bot, ">")
        with patch.object(first.commands, "execute", new_callable=AsyncMock):
            async with first.run_test() as pilot:
                field = first.query_one(Input)
                for command in ("one", "two"):
                    field.value = command
                    await pilot.press("enter")
                    await first.command_task

        async with LiveConsole(bot, ">").run_test() as pilot:
            field = pilot.app.query_one(Input)
            field.value = "my draft"
            await pilot.press("up")
            self.assertEqual(field.value, "two")
            await pilot.press("up", "up")
            self.assertEqual(field.value, "one")
            await pilot.press("down", "down", "down")
            self.assertEqual(field.value, "my draft")
            field.value = "play one two"
            field.cursor_position = len("play one")
            await pilot.press("ctrl+backspace")
            self.assertEqual(field.value, "play  two")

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
                lines = dashboard.query_one(OutputLog).text
                self.assertIn("Pong", lines)
                self.assertIn("Speaker: hello", lines)
                send.assert_not_awaited()

    async def test_mouse_selection_survives_new_output_and_copies(self):
        # Keep asyncio diagnostics out of the three-line selection fixture.
        self.enterContext(patch.object(OutputLog, "begin_capture_print"))
        bot = Mock(voice_clients=[])
        bot.is_ready.return_value = False
        dashboard = LiveConsole(bot, ">")
        async with dashboard.run_test() as pilot:
            output = dashboard.query_one(OutputLog)
            output.line_limit = 3
            output.write("alpha\nbeta")
            await pilot.pause()
            x = output.content_region.x - output.region.x
            y = output.content_region.y - output.region.y + output.wrapped_document.location_to_offset((1, 0)).y
            await pilot.mouse_down(output, offset=(x, y))
            await pilot.hover(output, offset=(x + 4, y + 1))
            await pilot.mouse_up(output, offset=(x + 4, y + 1))
            output.write("gamma")
            self.assertEqual(output.text, "alpha\nbeta\ngamma")
            self.assertEqual(output.selected_text, "alpha\nbeta")
            await pilot.press("ctrl+c")
            self.assertEqual(dashboard.clipboard, "alpha\nbeta")
            dashboard.copy_to_clipboard("")
            await pilot.click("#copy-log")
            self.assertEqual(dashboard.clipboard, "alpha\nbeta")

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
        peak = 0.5
        voice.level_snapshot.side_effect = lambda now, *, include_packets: {7: LevelWindow(peak, now, ())}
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
                peak = 1.0
                await dashboard.refresh_status()
                levels = str(dashboard.query_one("#levels", Static).content)
                self.assertIn("100%", levels)
                self.assertFalse(voice.level_snapshot.call_args.kwargs["include_packets"])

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
