import asyncio
import io
import os
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from weakref import WeakValueDictionary

import discord
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from vcbot import destinations, main as app, terminal
from vcbot.archive import AUDIO_ONLY_MARKER, write_status
from vcbot.navigation import Entry


class TerminalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.bot = app.SelfBot(
            command_prefix=app.command_prefix, help_command=app.EphemeralHelpCommand(), user_bot=True,
        )
        await self.enterAsyncContext(self.bot)
        self.bot._connection.user = SimpleNamespace(id=1, display_name="Owner", voice=None)
        self.bot._ready.set()
        for name in ("ping", "join", "vc_active", "log", "rolling", "list", "discover", "stats", "record", "sessions"):
            self.bot.add_command(app.bot.get_command(name).copy())
        self.console = terminal.Terminal(self.bot, ">")
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.send_message = self.enterContext(patch.object(self.bot.http, "send_message", new_callable=AsyncMock))
        self.enterContext(patch.multiple(
            app, COMMAND_PREFIX=">", remote_voice_clients=WeakValueDictionary(),
            preparing_recording={}, last_recorded_channel={}, last_terminal_recording=None,
        ))

    async def asyncTearDown(self):
        self.send_message.assert_not_awaited()

    async def test_archive_lists_filters_and_reads_session_without_a_voice_connection(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.config, "settings", replace(app.config.settings, recordings_dir=root)))
        names = ("20261201T120000Z-17-older", "20261202T120000Z-17-newer", "20261203T120000Z-18-other")
        for name in names:
            directory = root / name
            directory.mkdir()
            (directory / "transcript.txt").write_text("first line\nlast line\n", encoding="utf-8")
        (root / names[1] / "42.wav").touch()
        write_status(root / names[1], "complete")
        write_status(root / names[2], "active")
        await self.console.execute("sessions")
        listing = self.output.getvalue()
        self.assertLess(listing.index(names[2]), listing.index(names[1]))
        self.assertLess(listing.index(names[1]), listing.index(names[0]))
        self.assertIn("other · interrupted", listing)
        self.assertIn("older · archived", listing)
        await self.console.execute("sessions list --channel 17 --speaker 42 --since 2026-12-02 --limit 1")
        self.assertEqual(self.output.getvalue()[len(listing):].splitlines(),
                         ["Recording sessions (newest first)", f"{names[1]} · complete · channel 17"])
        await self.console.execute(f"sessions show {names[1]} 1")
        self.assertTrue(self.output.getvalue().endswith(f"{names[1]} · complete\nlast line\n"))
        await self.console.execute("sessions show ../private")
        self.assertTrue(self.output.getvalue().endswith("No recording found for that session ID.\n"))
        tied = root / "20261203T120000Z-18-z"
        tied.mkdir()
        (tied / "transcript.txt").touch()
        start = len(self.output.getvalue())
        await self.console.execute("sessions list --limit 1")
        self.assertEqual(self.output.getvalue()[start:].splitlines(),
                         ["Recording sessions (newest first)", f"{tied.name} · archived · channel 18"])

    async def test_session_archive_does_not_read_or_send_transcripts_to_discord_chat(self):
        ctx = SimpleNamespace(send=AsyncMock())
        with patch.object(app, "find_session") as find:
            await app.sessions.callback(ctx, args="show 20261202T120000Z-17-newer")
        find.assert_not_called()
        ctx.send.assert_awaited_once_with("Session archives are available only in the local terminal.")

    async def test_archive_shows_audio_only_session_without_a_transcript(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.config, "settings", replace(app.config.settings, recordings_dir=root)))
        directory = root / "20261202T120000Z-17-audio"
        directory.mkdir()
        (directory / AUDIO_ONLY_MARKER).touch()
        write_status(directory, "complete")
        with patch.object(app, "transcript_tail") as tail:
            await self.console.execute("sessions")
            await self.console.execute(f"sessions show {directory.name}")
        tail.assert_not_called()
        self.assertIn(f"{directory.name} · complete · channel 17 · audio only", self.output.getvalue())
        self.assertIn("Per-speaker WAVs are in the session directory", self.output.getvalue())

    async def test_real_help_and_log_commands_write_locally(self):
        await self.console.execute("help")
        await self.console.execute(">ping")
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "transcript.txt").write_text("line\n", encoding="utf-8")
        transcript = "transcript " * 210 + "\x1b[2J"
        with patch.object(app, "last_terminal_recording", root), \
             patch.object(app, "transcript_tail", return_value=transcript) as tail:
            await self.console.execute("log 12")
        self.assertIn("Pong!", self.output.getvalue())
        self.assertIn("Show the Discord gateway latency", self.output.getvalue())
        self.assertIn(transcript.removesuffix("\x1b[2J"), self.output.getvalue())
        self.assertNotIn("\x1b", self.output.getvalue())
        tail.assert_called_once_with(0, 12, root / "transcript.txt")

    async def test_terminal_log_uses_last_recording_after_voice_disconnects(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        directory = root / "20261202T120000Z-17-test"
        directory.mkdir()
        (directory / "transcript.txt").write_text("kept after leave\n", encoding="utf-8")
        self.console.channel = SimpleNamespace(id=999, guild=None)
        with patch.object(app, "last_terminal_recording", directory):
            await self.console.execute("log 5")
        self.assertIn("kept after leave", self.output.getvalue())

    async def test_rolling_is_unavailable_in_the_terminal(self):
        self.assertNotIn("rolling", self.console.completion_commands())
        await self.console.execute("help")
        self.assertNotIn("rolling", self.output.getvalue())
        for line in ("help rolling", "rolling", ">rolling 3"):
            await self.console.execute(line)
            self.assertTrue(self.output.getvalue().endswith("Unknown command. Type help to list commands.\n"))

    async def test_prefix_that_overlaps_command_name(self):
        self.console.prefix = "p"
        with patch.object(app, "COMMAND_PREFIX", "p"):
            await self.console.execute("ping")
            await self.console.execute("pping")
        self.assertEqual(self.output.getvalue().count("Pong!"), 2)

    async def test_list_selects_dms_or_servers_by_argument_without_a_chat(self):
        dm = MagicMock(id=44)
        dm.__str__.return_value = "Direct Message with Alice"
        group = MagicMock(id=45)
        group.__str__.return_value = "Study Group"
        guild = MagicMock(id=72)
        guild.__str__.return_value = "My Server"
        self.bot._connection._guilds[guild.id] = guild
        with patch.object(self.bot, "fetch_private_channels", new=AsyncMock(return_value=[dm, group])) as fetch:
            await self.console.execute("list")
            await self.console.execute("list channels")
            await self.console.execute("list servers")
            fetch.assert_not_awaited()
            await self.console.execute(">list DMs")
        fetch.assert_awaited_once_with()
        output = self.output.getvalue()
        self.assertEqual(output.count("Usage:"), 2)
        self.assertIn("My Server — `72`", output)
        self.assertIn("Direct Message with Alice — `44`", output)
        self.assertIn("Study Group — `45`", output)

    async def test_terminal_join_routes_followup_commands_without_a_chat(self):
        guild = Mock(id=2, voice_client=None, me=self.bot.user)
        channel = Mock(
            spec=discord.VoiceChannel, id=3, guild=guild, mention="<#3>",
            jump_url="https://discord.com/channels/2/3",
        )
        voice = Mock(guild=guild, channel=channel, recording=None, finishing=None)
        voice.is_playing.return_value = voice.is_paused.return_value = False
        guild.get_channel.return_value = channel

        async def connect(**kwargs):
            guild.voice_client = voice
            return voice

        channel.connect = AsyncMock(side_effect=connect)
        with patch.object(self.bot, "get_guild", return_value=guild):
            await self.console.execute("join https://discord.com/channels/2/3")
            await self.console.execute("vc_active")
            self.assertIs(self.console.channel, channel)
            self.bot._connection._add_voice_client(guild.id, voice)
            self.addCleanup(self.bot._connection._remove_voice_client, guild.id)
            self.bot._connection._add_voice_client(5, Mock())
            self.addCleanup(self.bot._connection._remove_voice_client, 5)
            await self.console.execute(":use clear")
            await self.console.execute("leave")
        self.assertNotIn(0, app.remote_voice_clients)
        self.assertIn("Connected to <https://discord.com/channels/2/3>", self.output.getvalue())
        self.assertIn("Connected", self.output.getvalue())
        voice.disconnect.assert_not_called()

    async def test_browser_join_failure_preserves_command_channel(self):
        previous = Mock(spec=discord.DMChannel, id=10, guild=None)
        self.console.channel = previous
        channel = Mock(spec=discord.DMChannel, id=44, guild=None, connect=AsyncMock(side_effect=TimeoutError))
        with patch.object(self.console.tree, "resolve_join", new=AsyncMock(return_value=channel)):
            await self.console.execute("join Alice")
        channel.connect.assert_awaited_once()
        self.assertIs(self.console.channel, previous)

    async def invoke_discord(self, channel, text):
        message = SimpleNamespace(
            id=123, content=text, channel=channel, guild=None, author=self.bot.user,
            attachments=[], created_at=discord.utils.utcnow(), edited_at=None, _state=self.bot._connection,
        )
        with patch.object(app.EphemeralContext, "send", new_callable=AsyncMock) as send:
            await self.bot.invoke(await self.bot.get_context(message))
        return send

    async def test_discord_rolling_shows_the_requested_tail_of_the_routed_archive(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.config, "settings", replace(app.config.settings, recordings_dir=root)))
        channel = Mock(spec=discord.DMChannel, id=44, guild=None)
        app.last_recorded_channel[44] = 17
        directory = root / "20261202T120000Z-17-test"
        directory.mkdir()
        (directory / "transcript.txt").write_text("first\nsecond\nthird\n", encoding="utf-8")

        send = await self.invoke_discord(channel, ">rolling 2")

        self.assertEqual(send.await_args.args[0], "Rolling transcript:\nsecond\nthird")
        self.assertIsNone(send.await_args.kwargs["delete_after"])
        self.assertFalse(self.bot.rolling_tasks)

    async def test_discord_private_join_can_be_recorded_from_terminal(self):
        channel = Mock(spec=discord.DMChannel, id=44, guild=None)
        voice = Mock(guild=None, channel=channel, recording=None, finishing=None)

        async def connect(**kwargs):
            self.bot._connection._add_voice_client(self.bot.user.id, voice)
            self.addCleanup(self.bot._connection._remove_voice_client, self.bot.user.id)
            return voice

        channel.connect = AsyncMock(side_effect=connect)
        await self.invoke_discord(channel, ">join")
        with patch.object(app, "prepare_model", return_value="cpu"):
            await self.console.execute(">record base")
        voice.start_recording.assert_called_once_with("base", language="en", vad=app.vad_default)
        self.assertEqual(app.last_terminal_recording, voice.start_recording.return_value.directory)
        self.assertIn("Recording audio and transcribing a DM call", self.output.getvalue())

    async def test_discord_log_reads_the_live_recording_started_from_terminal(self):
        guild = Mock(id=2, voice_client=None, me=self.bot.user)
        channel = Mock(spec=discord.VoiceChannel, id=3, guild=guild, jump_url="https://discord.com/channels/2/3")
        voice = Mock(guild=guild, channel=channel, recording=None, finishing=None)
        guild.get_channel.return_value = channel
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.config, "settings", replace(app.config.settings, recordings_dir=root)))
        directory = root / "20261202T120000Z-3-test"
        directory.mkdir()
        path = directory / "transcript.txt"
        path.write_text("first line\nlast line\n", encoding="utf-8")

        async def connect(**kwargs):
            guild.voice_client = voice
            self.bot._connection._add_voice_client(guild.id, voice)
            self.addCleanup(self.bot._connection._remove_voice_client, guild.id)
            return voice

        def start_recording(*args, **kwargs):
            voice.recording = SimpleNamespace(
                directory=directory, channel_id=channel.id, transcript_path=path, audio_only=False,
                transcript_changed=asyncio.Event(), transcript_finished=False,
            )
            return voice.recording

        channel.connect = AsyncMock(side_effect=connect)
        voice.start_recording.side_effect = start_recording
        dm = Mock(spec=discord.DMChannel, id=44, guild=None)
        with patch.object(self.bot, "get_guild", return_value=guild):
            await self.console.execute("join https://discord.com/channels/2/3")
        with patch.object(app, "prepare_model", return_value="cpu"):
            await self.console.execute(">record base")
        voice.start_recording.assert_called_once_with("base", language="en", vad=app.vad_default)
        reply = await self.invoke_discord(dm, ">log 1")
        self.assertEqual(reply.await_args.args[0], "Transcript:\nlast line")
        reply = await self.invoke_discord(dm, ">rolling 1")
        self.assertEqual(reply.await_args.args[0], "Rolling transcript:\nlast line")

        other_guild_id = 5
        self.bot._connection._add_voice_client(other_guild_id, Mock())
        try:
            reply = await self.invoke_discord(dm, ">log 1")
        finally:
            self.bot._connection._remove_voice_client(other_guild_id)
        self.assertEqual(reply.await_args.args[0], "No recording found for this channel.")

        voice.recording = None
        reply = await self.invoke_discord(dm, ">log 1")
        self.assertEqual(reply.await_args.args[0], "No recording found for this channel.")

    async def test_recording_controls_run_locally_without_a_selected_chat(self):
        guild = Mock()
        voice = Mock(guild=guild)
        guild.voice_client = voice
        voice.recording.excluded = {42}
        voice.recording.health.return_value = ["Live recording health"]
        voice.speakers = {}
        self.bot._connection._add_voice_client(2, voice)
        self.addCleanup(self.bot._connection._remove_voice_client, 2)
        await self.console.execute("stats")
        await self.console.execute("record excluded")
        await self.console.execute("record include 42")
        self.assertIn("Live recording health", self.output.getvalue())
        self.assertIn("Excluded from this recording", self.output.getvalue())
        voice.set_recording_exclusion.assert_called_once_with(42, False)

    async def test_select_uncached_group_call_then_join(self):
        channel = Mock(spec=discord.GroupChannel, id=44, guild=None, connect=AsyncMock())
        with patch.object(self.bot, "fetch_channel", new=AsyncMock(return_value=channel)) as fetch:
            await self.console.execute(":use https://discord.com/channels/@me/44")
            await self.console.execute("join")
            await self.console.execute(":use https://discord.com/channels/99/44")
        fetch.assert_awaited_with(44)
        channel.connect.assert_awaited_once()
        self.assertFalse(channel.connect.await_args.kwargs["ring"])
        self.assertIs(self.console.channel, channel)
        self.assertIn("matches the link", self.output.getvalue())
        await self.console.execute(":use clear")
        self.assertIs(self.console.channel, terminal.NO_CHANNEL)

    async def test_browse_guild_categories_and_join_a_named_voice_channel(self):
        guild = SimpleNamespace(id=72, name="My Server", me=self.bot.user, voice_client=None)
        guild.categories = [SimpleNamespace(id=73, name="Team Calls"), SimpleNamespace(id=74, name="Private")]
        lobby = Mock(spec=discord.VoiceChannel, id=75, guild=guild, category_id=None, user_limit=0, members=[])
        team = Mock(spec=discord.VoiceChannel, id=76, guild=guild, category_id=73, user_limit=0, members=[])
        hidden = Mock(spec=discord.VoiceChannel, id=77, guild=guild, category_id=74, user_limit=0, members=[])
        lobby.name, team.name, hidden.name = "Lobby", "Daily Sync", "Hidden Voice"
        for channel in (lobby, team, hidden):
            channel.permissions_for.return_value = discord.Permissions(view_channel=channel is not hidden, connect=True)
        guild.voice_channels = [lobby, team, hidden]
        guild.get_channel = {channel.id: channel for channel in guild.voice_channels}.get
        self.bot._connection._guilds[guild.id] = guild
        voice = Mock(guild=guild, channel=team, recording=None, finishing=None)
        voice.is_paused.return_value = voice.is_playing.return_value = False

        async def connect(**kwargs):
            guild.voice_client = voice
            return voice

        team.connect = AsyncMock(side_effect=connect)
        team.mention = "<#76>"
        for line in (":ls", ":cd guilds", ":ls", ":cd My Server", ":ls", ":cd Team Calls",
                     ":pwd", ":ls", ">join Daily Sync", "vc_active", ":cd ..", ":pwd"):
            await self.console.execute(line)

        output = self.output.getvalue()
        self.assertIn("guilds/", output)
        self.assertIn("dms/", output)
        self.assertIn("Team Calls/  [73]", output)
        self.assertIn("Lobby  [75]  (>join 75)", output)
        self.assertIn("/guilds/My Server/Team Calls", output)
        self.assertIn("Daily Sync  [76]  (>join 76)", output)
        self.assertIn("Connected to <#76>", output)
        self.assertNotIn("Hidden Voice", output)
        self.assertNotIn("Private/", output)
        self.assertIs(self.console.channel, team)
        self.assertEqual(self.console.tree.path, "/guilds/My Server")
        team.connect.assert_awaited_once()
        await self.console.execute(":cd /")
        self.assertIs(await self.console.tree.resolve_join("My Server/Team Calls/Daily Sync"), team)

    async def test_browse_uncached_dms_and_join_by_path_or_id_without_ringing(self):
        recipient = SimpleNamespace(display_name="Alice")
        dm = Mock(spec=discord.DMChannel, id=44, guild=None, recipient=recipient, connect=AsyncMock())
        group = MagicMock(spec=discord.GroupChannel, id=45, guild=None, connect=AsyncMock())
        group.__str__.return_value = "Alice"
        with patch.object(self.bot, "fetch_private_channels", new=AsyncMock(return_value=[dm, group])) as fetch:
            for line in (":cd /dms", ":ls", ">join Alice", ">join 44", ":cd /", ":ls /dms", "join /dms/45"):
                await self.console.execute(line)
        output = self.output.getvalue()
        self.assertIn("Alice  [44]  (>join 44)", output)
        self.assertIn("Alice  [45]  (>join 45)", output)
        self.assertIn("Alice  [45]  (>join /dms/45)", output)
        self.assertIn("ambiguous", output)
        self.assertIs(self.console.channel, group)
        self.assertEqual(fetch.await_count, 2)
        for channel in (dm, group):
            channel.connect.assert_awaited_once()
            self.assertFalse(channel.connect.await_args.kwargs["ring"])

    async def test_prompt_completes_commands_paths_joins_and_favorites(self):
        def complete(text):
            completer = terminal.ConsoleCompleter(self.console)
            return {completion.text for completion in completer.get_completions(
                Document(text, len(text)), None
            )}

        self.console.cache_directory((), [
            Entry("guilds", "guilds"), Entry("dms", "dms"),
            Entry("General", "channel", 5, SimpleNamespace()),
        ])
        self.console.cache_directory((Entry("guilds", "guilds"),), [Entry("Test", "guild", 10)])
        with patch.object(terminal, "read_favorites", return_value={"home": [1, 2]}):
            self.assertIn("guilds/", complete(":cd gu"))
            self.assertEqual({":ls", ":cd", ":pwd", ":use", ":where", ":quit"} - complete(":"), set())
            self.assertIn("sessions", complete("ses"))
            self.assertIn(">sessions", complete(">ses"))
            self.assertIn("guilds/Test/", complete(":cd guilds/"))
            self.assertIn("guilds/10/", complete(":cd guilds/"))
            self.assertIn("General", complete("join Ge"))
            self.assertIn("5", complete("join 5"))
            self.assertIn("@home", complete("join @h"))
            self.assertIn("home", complete("favorite remove h"))
            self.assertNotIn("@home", complete("favorite remove h"))

    async def test_completion_caches_command_names_and_prefetches_nested_paths(self):
        first = self.console.completion_commands()
        self.assertIs(first, self.console.completion_commands())

        root = [
            Entry("guilds", "guilds"), Entry("dms", "dms"),
        ]
        guilds = [Entry("Test", "guild", 10)]
        guild = [Entry("Text", "category", 11)]
        category = [Entry("Lobby", "channel", 12, SimpleNamespace())]
        mapping = {
            (): root,
            (root[0],): guilds,
            (root[0], guilds[0]): guild,
            (root[0], guilds[0], guild[0]): category,
        }

        async def entries(directory, refresh=False):
            return mapping[directory]

        with patch.object(self.console.tree, "entries", new=entries):
            await self.console.prefetch_nested((), depth=4)

        def complete(text):
            completer = terminal.ConsoleCompleter(self.console)
            return {completion.text for completion in completer.get_completions(
                Document(text, len(text)), None
            )}

        self.assertIn("guilds/Test/", complete(":cd guilds/"))
        self.assertIn("guilds/Test/Text/", complete(":cd guilds/Test/"))
        self.assertIn("guilds/Test/Text/Lobby", complete("join guilds/Test/Text/Lo"))

    async def test_completion_handles_spaces_folders_servers_and_discover_flags(self):
        root = (Entry("guilds", "guilds"), Entry("dms", "dms"))
        guilds = (Entry("My Server", "guild", 10),)
        guild = (Entry("Team Calls", "category", 11),)
        category = (Entry("Daily Sync", "channel", 12, SimpleNamespace()),)
        self.console.cache_directory((), root)
        self.console.cache_directory((root[0],), guilds)
        self.console.cache_directory((root[0], guilds[0]), guild)
        self.console.cache_directory((root[0], guilds[0], guild[0]), category)
        server = SimpleNamespace(id=10, name="My Server")
        self.bot._connection._guilds[10] = server

        def complete(text):
            completer = terminal.ConsoleCompleter(self.console)
            return {completion.text for completion in completer.get_completions(
                Document(text, len(text)), None
            )}

        self.assertIn("guilds/", complete("join gu"))
        self.assertIn("guilds/My Server/", complete(":cd guilds/My"))
        self.assertIn("guilds/My Server/Team Calls/", complete("join guilds/My Server/"))
        self.assertIn(
            "guilds/My Server/Team Calls/Daily Sync",
            complete("join guilds/My Server/Team Calls/D"),
        )
        self.assertIn("My Server", complete("discover My"))
        self.assertIn("--sort My Server", complete("discover --sort My"))
        self.assertIn("--sort", complete("discover --"))
        self.assertIn("servers", complete("list s"))
        self.assertIn("dms", complete("list d"))

    async def test_completion_favorites_reuse_an_mtime_checked_cache(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(app.config, "settings", replace(app.config.settings, recordings_dir=root)))
        path = root / ".voice-favorites-1.json"
        path.write_text('{"home": [1, 2]}', encoding="utf-8")
        self.addCleanup(destinations._favorites_cache.pop, path, None)
        with patch.object(destinations.json, "loads", wraps=destinations.json.loads) as loads:
            self.assertEqual(destinations.read_favorites(1), {"home": [1, 2]})
            self.assertEqual(destinations.read_favorites(1), {"home": [1, 2]})
            self.assertEqual(loads.call_count, 1)
            path.write_text('{"away": [3, 4]}', encoding="utf-8")
            os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
            self.assertEqual(destinations.read_favorites(1), {"away": [3, 4]})
            self.assertEqual(loads.call_count, 2)

    async def test_prompt_accepts_input_and_exits(self):
        with create_pipe_input() as pipe:
            session = terminal.PromptSession(input=pipe, output=DummyOutput())
            pipe.send_text("ping\n:quit\n")
            with patch.object(terminal, "PromptSession", return_value=session):
                await asyncio.wait_for(self.console.run(), timeout=5)
        self.assertIn("Pong!", self.output.getvalue())

    async def test_prompt_history_persists_in_the_shared_state_file(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"XDG_STATE_HOME": str(root)}))
        captured = {}
        session_class = terminal.PromptSession
        with create_pipe_input() as pipe:
            def session_factory(**kwargs):
                captured.update(kwargs)
                return session_class(input=pipe, output=DummyOutput(), **kwargs)

            pipe.send_text("ping\n:quit\n")
            with patch.object(terminal, "PromptSession", side_effect=session_factory):
                await asyncio.wait_for(self.console.run(), timeout=5)
        path = root / "vcbot" / "command-history"
        self.assertTrue(path.exists())
        history = list(terminal.FileHistory(path).load_history_strings())
        self.assertIn("ping", history)
        self.assertIn(":quit", history)
        self.assertIsInstance(captured["history"], terminal.FileHistory)

    async def test_discover_defaults_to_the_currently_browsed_server_and_category(self):
        guild = SimpleNamespace(id=72, name="My Server", me=self.bot.user, voice_client=None)
        guild.categories = [SimpleNamespace(id=73, name="Team Calls")]
        channel = Mock(spec=discord.VoiceChannel, id=76, guild=guild, category_id=73, user_limit=0, members=[])
        channel.name = "Daily Sync"
        channel.permissions_for.return_value = discord.Permissions(view_channel=True, connect=True)
        guild.voice_channels = [channel]
        self.bot._connection._guilds[guild.id] = guild
        for line in (":cd /guilds/My Server", "discover --sort", ":cd Team Calls", "discover"):
            await self.console.execute(line)
        output = self.output.getvalue()
        self.assertEqual(output.count("**Voice channels in My Server**"), 2)
        self.assertIn("Daily Sync", output)
        self.assertIn(">join 72 76", output)

    async def test_end_of_input_exits_without_invoking_a_command(self):
        session = Mock(prompt_async=AsyncMock(side_effect=EOFError))
        with patch.object(terminal, "PromptSession", return_value=session), \
             patch.object(self.bot, "invoke", new_callable=AsyncMock) as invoke:
            await self.console.run()
        invoke.assert_not_awaited()


class TerminalLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_terminal_runner_closes_gateway(self):
        bot = AsyncMock()
        gateway_started = asyncio.Event()

        async def start(token):
            gateway_started.set()
            await asyncio.Future()

        bot.start.side_effect = start
        with patch.object(terminal.Terminal, "run", side_effect=gateway_started.wait):
            await asyncio.wait_for(terminal.run_terminal(bot, "test-token", ">"), timeout=5)
        bot.start.assert_awaited_once_with("test-token")
        bot.close.assert_awaited_once()

    async def test_shared_bot_close_waits_for_recordings_after_disconnecting(self):
        bot = app.SelfBot(command_prefix=">", user_bot=True)
        disconnected = asyncio.Event()

        async def wait_for_recordings():
            self.assertTrue(disconnected.is_set())

        with patch.object(app.commands.Bot, "close", new_callable=AsyncMock, side_effect=disconnected.set), \
             patch.object(app, "wait_for_recordings", side_effect=wait_for_recordings) as drain:
            await bot.close()
        drain.assert_awaited_once()

    async def test_login_failure_closes_client_and_surfaces_the_error(self):
        bot = AsyncMock()
        bot.start.side_effect = discord.LoginFailure("invalid token")

        async def wait_for_input():
            await asyncio.Future()

        with patch.object(terminal.Terminal, "run", side_effect=wait_for_input), \
             self.assertRaisesRegex(discord.LoginFailure, "invalid token"):
            await asyncio.wait_for(terminal.run_terminal(bot, "test-token", ">"), timeout=5)
        bot.close.assert_awaited_once()
