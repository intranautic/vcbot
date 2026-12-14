import asyncio
import gc
import json
import unittest
import weakref
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from weakref import WeakKeyDictionary, WeakValueDictionary

import discord
from discord.ext import commands

from vcbot import config, main as app, transcription
from vcbot.transcription import LevelWindow


class CommandRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_owner_has_normal_prefix_and_other_users_must_mention_public_commands(self):
        client = SimpleNamespace(user=SimpleNamespace(id=123))
        with patch.object(app, "COMMAND_PREFIX", "!?"):
            for author, text, expected in (
                (123, "!?record", "!?"),
                (456, "!?tts hello", []),
                (456, "<@123> !?tts hello", "<@123> !?"),
                (456, "<@!123>!?tts", "<@!123>!?"),
                (456, "<@123> !?log 5", "<@123> !?"),
                (456, "<@!123>!?rolling", "<@!123>!?"),
                (456, "<@123> !?rolling 10", "<@123> !?"),
                (456, "!?log 5", []),
                (456, "!?rolling", []),
                (456, "<@123> !?logger", []),
                (456, "<@123> !?rollingx", []),
                (456, "<@123> !?ttsx", []),
                (456, "<@123> !?record", []),
                (456, "<@321> !?tts hello", []),
            ):
                with self.subTest(author=author, text=text):
                    message = SimpleNamespace(author=SimpleNamespace(id=author), content=text)
                    self.assertEqual(app.command_prefix(client, message), expected)

    async def test_model_lifecycle_starts_preload_and_idle_eviction_once(self):
        bot = app.SelfBot(command_prefix=">", user_bot=True)
        settings = config.Settings(preload_model=True, whisper_idle_seconds=60)
        with patch.object(config, "settings", settings), \
             patch.object(app, "_preload_configured_model", new=AsyncMock()), \
             patch.object(app, "_evict_idle_models", new=AsyncMock()), \
             patch.object(bot, "_spawn_model_task", wraps=bot._spawn_model_task) as spawn:
            bot.start_model_lifecycle()
            bot.start_model_lifecycle()
            await asyncio.gather(*bot.model_tasks)
            await asyncio.sleep(0)
        self.assertEqual(spawn.call_count, 2)
        self.assertFalse(bot.model_tasks)

    async def test_configured_model_preloads_and_logs_the_device(self):
        settings = config.Settings(whisper_model="tiny")
        with patch.object(config, "settings", settings), \
             patch.object(app, "prepare_model", return_value="cpu") as prepare, \
             patch.object(app.logger, "info") as info:
            await app._preload_configured_model()
        prepare.assert_called_once_with("tiny")
        self.assertEqual(info.call_args.args[1:], ("tiny", "cpu"))

    async def test_ephemeral_context_supplies_default_but_respects_override(self):
        with patch.object(config, "settings", config.Settings(reply_delete_after=9)), \
             patch.object(commands.Context, "send", new_callable=AsyncMock) as send:
            await app.EphemeralContext.send(object.__new__(app.EphemeralContext), "default")
            await app.EphemeralContext.send(object.__new__(app.EphemeralContext), "keep", delete_after=None)
        self.assertEqual([call.kwargs["delete_after"] for call in send.await_args_list], [9, None])

    async def test_list_servers_paginates_and_disables_mentions(self):
        guilds = []
        for i in reversed(range(60)):
            guild = MagicMock(id=i)
            guild.__str__.return_value = f"**{i:02}** @everyone {'🎙' * 35}"
            guilds.append(guild)
        ctx = SimpleNamespace(bot=SimpleNamespace(guilds=guilds), send=AsyncMock())
        await app.list_destinations.callback(ctx, category="servers")
        self.assertGreater(ctx.send.await_count, 1)
        pages = []
        for call in ctx.send.await_args_list:
            page = call.args[0]
            self.assertLessEqual(len(page.encode("utf-16-le")), 4000)
            self.assertEqual(call.kwargs["allowed_mentions"].to_dict(), {"parse": []})
            pages.append(page)
        result = "\n".join(pages)
        self.assertIn(r"\*\*00\*\*", result)
        self.assertLess(result.index("`0`"), result.index("`59`"))

    async def test_private_voice_is_scoped_to_the_current_conversation(self):
        user = SimpleNamespace(id=1)
        voice = SimpleNamespace(channel=SimpleNamespace(id=10))
        ctx = SimpleNamespace(author=user, bot=SimpleNamespace(user=user, voice_client=voice, voice_clients=[]),
                              guild=None, channel=SimpleNamespace(id=11))
        with patch.object(app, "remote_voice_clients", WeakValueDictionary()):
            self.assertIsNone(app.voice_in_context(ctx))
            ctx.channel.id = 10
            self.assertIs(app.voice_in_context(ctx), voice)

    async def test_remote_connection_is_owner_only_and_stale_mapping_is_removed(self):
        guild = SimpleNamespace(voice_client=None)
        voice = Mock(guild=guild)
        guild.voice_client = voice
        owner = SimpleNamespace(id=1)
        ctx = SimpleNamespace(author=SimpleNamespace(id=2), bot=SimpleNamespace(user=owner),
                              channel=SimpleNamespace(id=10))
        with patch.object(app, "remote_voice_clients", WeakValueDictionary({10: voice})):
            self.assertIsNone(app.remote_voice_in_context(ctx))
            ctx.author = owner
            self.assertIs(app.remote_voice_in_context(ctx), voice)
            guild.voice_client = None
            self.assertIsNone(app.remote_voice_in_context(ctx))
            self.assertNotIn(10, app.remote_voice_clients)

    async def test_shared_voice_requires_owner_and_one_connected_client(self):
        owner = SimpleNamespace(id=1)
        voice, other = Mock(), Mock()
        voice.is_connected.return_value = True
        other.is_connected.return_value = False
        bot = SimpleNamespace(user=owner, voice_client=None, voice_clients=[voice, other])
        ctx = SimpleNamespace(author=owner, bot=bot, guild=None, channel=SimpleNamespace(id=1234))
        self.assertIs(app.voice_in_context(ctx), voice)
        other.is_connected.return_value = True
        self.assertIsNone(app.voice_in_context(ctx))
        ctx.author = SimpleNamespace(id=2)
        other.is_connected.return_value = False
        self.assertIsNone(app.voice_in_context(ctx))


class CommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        settings = config.Settings()
        self.enterContext(patch.object(config, "settings", settings))
        self.enterContext(patch.multiple(
            app, COMMAND_PREFIX=settings.prefix, preparing_playback=set(),
            preparing_recording={}, last_recorded_channel={}, last_terminal_recording=None,
            remote_voice_clients=WeakValueDictionary(),
            playback_labels=WeakKeyDictionary(), playback_queues=WeakKeyDictionary(), vad_default=False,
        ))
        author = SimpleNamespace(id=1)
        self.ctx = SimpleNamespace(author=author, bot=SimpleNamespace(user=author, voice_client=None, voice_clients=[]),
                                   channel=SimpleNamespace(id=10), guild=None, send=AsyncMock())
        self.voice = Mock(channel=SimpleNamespace(id=10), guild=None, recording=None, finishing=None)
        self.voice.is_connected.return_value = True
        self.voice.is_playing.return_value = False
        self.voice.is_paused.return_value = False

    async def invoke_command(self, name, *args, **kwargs):
        await app.bot.get_command(name).callback(self.ctx, *args, **kwargs)

    async def test_join_private_call_without_ringing(self):
        self.ctx.channel = Mock(spec=discord.DMChannel, id=10, guild=None, connect=AsyncMock(return_value=self.voice))
        await self.invoke_command("join")
        self.ctx.channel.connect.assert_awaited_once_with(
            cls=app.TranscribingVoiceClient, timeout=config.settings.voice_timeout, ring=False,
        )
        self.assertIn("Connected to this DM call", self.ctx.send.await_args.args[0])

    async def test_discover_filters_private_and_full_channels(self):
        def channel(channel_id, *, visible, limit=0):
            return SimpleNamespace(
                id=channel_id, name=f"Room {channel_id}", members=[object()], user_limit=limit,
                permissions_for=lambda member: SimpleNamespace(view_channel=visible, connect=True, move_members=False),
            )

        guild = SimpleNamespace(id=2, name="Example Server", me=object(),
                                voice_channels=[channel(10, visible=True), channel(11, visible=False),
                                                channel(12, visible=True, limit=1)])
        self.ctx.bot.guilds = [guild]
        await self.invoke_command("discover", server="example server")
        message = self.ctx.send.await_args.args[0]
        self.assertIn("1 connected · `>join 2 10`", message)
        self.assertNotIn("Room 11", message)
        self.assertNotIn("Room 12", message)

    async def test_discover_sort_orders_by_connected_users_and_keeps_ties_in_server_order(self):
        permissions = SimpleNamespace(view_channel=True, connect=True, move_members=False)
        channels = [
            Mock(id=channel_id, members=[object()] * count, user_limit=0,
                 permissions_for=Mock(return_value=permissions))
            for channel_id, count in ((10, 0), (11, 3), (12, 1), (13, 3))
        ]
        for channel in channels:
            channel.name = f"Room {channel.id}"
        guild = SimpleNamespace(id=2, name="Example Server", me=object(), voice_channels=channels)
        self.ctx.guild = guild
        self.ctx.bot.guilds = [guild]
        self.ctx.bot.get_guild = Mock(return_value=guild)
        for args, expected in (
            ("", [10, 11, 12, 13]),
            ("--sort", [11, 13, 12, 10]),
            ("--sort Example Server", [11, 13, 12, 10]),
            ("2 --sort", [11, 13, 12, 10]),
        ):
            with self.subTest(args=args):
                await self.invoke_command("discover", server=args)
                message = self.ctx.send.await_args.args[0]
                self.assertEqual(
                    sorted(expected, key=lambda channel_id: message.index(f"`>join 2 {channel_id}`")), expected,
                )

    async def test_favorite_persists_ids_and_join_resolves_renamed_channel(self):
        guild = Mock(id=2, voice_client=self.voice)
        guild.name = "Server"
        channel = Mock(spec=discord.VoiceChannel, id=10, guild=guild, jump_url="https://discord.com/channels/2/10")
        channel.name = "Old name"
        guild.get_channel.return_value = channel
        self.voice.channel = channel
        self.voice.guild = guild
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.get_guild = Mock(return_value=guild)
        with TemporaryDirectory() as directory, patch.object(config, "settings",
                                                               config.Settings(recordings_dir=Path(directory))):
            await self.invoke_command("favorite", args="add Standup")
            channel.name = "New name"
            await self.invoke_command("favorite")
            self.assertIn("New name", self.ctx.send.await_args.args[0])
            await self.invoke_command("join", target="@standup")
            guild.get_channel.assert_called_with(10)
            self.assertIn(channel.jump_url, self.ctx.send.await_args.args[0])
            await self.invoke_command("favorite", args="remove standby")
            self.assertIn("No voice favorite", self.ctx.send.await_args.args[0])
            await self.invoke_command("favorite", args="remove standup")
            await self.invoke_command("join", target="@standup")
            self.assertIn("No voice favorite", self.ctx.send.await_args.args[0])

    async def test_queue_advances_after_skip_and_can_reorder_and_clear(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.play.side_effect = lambda *args, **kwargs: setattr(self.voice.is_playing, "return_value", True)

        def stop():
            self.voice.is_playing.return_value = False
            self.voice.play.call_args.kwargs["after"](None)

        self.voice.stop.side_effect = stop
        with patch.object(app, "load_audio_file", return_value=SimpleNamespace()) as load, \
             patch.object(app, "prepare_playback", new_callable=AsyncMock):
            await self.invoke_command("queue", args="add first.wav")
            state = app.playback_queues[self.voice]
            await state.task
            await self.invoke_command("queue", args="add second.wav")
            await self.invoke_command("queue", args="add third.wav")
            await self.invoke_command("queue", args="move 2 1")
            await self.invoke_command("skip")
            await asyncio.sleep(0)
            await state.task
            self.assertEqual([call.args[0] for call in load.call_args_list], ["first.wav", "third.wav"])
            await self.invoke_command("queue", args="clear")
            self.assertEqual(state.pending, [])
            self.assertTrue(self.voice.is_playing())

    async def test_record_exclude_dispatches_without_loading_whisper(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.recording = SimpleNamespace(excluded={42})
        with patch.object(app, "prepare_model") as prepare:
            await self.invoke_command("record", model="exclude <@!42>")
            self.voice.set_recording_exclusion.assert_called_with(42, True)
            await self.invoke_command("record", model="include 42")
            self.voice.set_recording_exclusion.assert_called_with(42, False)
            await self.invoke_command("record", model="excluded")
            self.assertIn("`42`", self.ctx.send.await_args.args[0])
        prepare.assert_not_called()

    async def test_levels_distinguishes_no_packets_silence_and_exclusion(self):
        users = [SimpleNamespace(id=i, display_name=name) for i, name in enumerate(("Quiet", "Missing", "Excluded"), 1)]
        self.ctx.bot.voice_client = self.voice
        self.voice.channel.members = users
        self.voice.recording = SimpleNamespace(vad=False, excluded={3})
        now = asyncio.get_running_loop().time()
        self.voice.level_snapshot.return_value = {1: LevelWindow(0.0, now, ((now, bytes(4)),))}
        await self.invoke_command("levels")
        message = self.ctx.send.await_args.args[0]
        self.assertIn("peak silence", message)
        self.assertIn("Missing (`2`): no packets", message)
        self.assertIn("Excluded (`3`): excluded", message)

    async def test_remote_join_tracks_the_destination_for_followup_commands(self):
        guild = Mock(voice_client=None)
        self.voice.guild = guild
        channel = Mock(spec=discord.VoiceChannel, id=20, guild=guild, jump_url="https://discord.com/channels/2/20")

        async def connect(**kwargs):
            guild.voice_client = self.voice
            return self.voice

        channel.connect = AsyncMock(side_effect=connect)
        guild.get_channel.return_value = channel
        self.ctx.bot.get_guild = Mock(return_value=guild)
        await self.invoke_command("join", target="<https://discord.com/channels/2/20>")
        self.ctx.bot.get_guild.assert_called_once_with(2)
        guild.get_channel.assert_called_once_with(20)
        self.assertIs(app.voice_in_context(self.ctx), self.voice)
        self.assertIn(channel.jump_url, self.ctx.send.await_args.args[0])

    async def test_tts_passes_options_to_speech_and_starts_playback(self):
        self.ctx.bot.voice_client = self.voice
        with patch.object(app, "synthesize_speech") as synthesize, \
             patch.object(app, "prepare_playback", new_callable=AsyncMock) as prepare:
            await self.invoke_command("tts", text="-v fr -s 160 -p 60 -a 80 Bonjour tout le monde")
        synthesize.assert_called_once_with("Bonjour tout le monde", "fr", speed=160, pitch=60, amplitude=80)
        prepare.assert_awaited_once_with(self.ctx, self.voice)
        self.assertIs(self.voice.play.call_args.args[0], synthesize.return_value)
        self.assertEqual(self.voice.play.call_args.kwargs["signal_type"], "voice")
        self.ctx.send.assert_not_awaited()

    async def test_playback_busy_rejects_without_loading_audio(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.is_paused.return_value = True
        with patch.object(app, "load_audio_file") as load:
            await self.invoke_command("play", query="clip.wav")
        load.assert_not_called()
        self.voice.play.assert_not_called()
        self.assertIn("already playing", self.ctx.send.await_args.args[0])

    async def test_play_stream_uses_music_signal_and_suppresses_title_mentions(self):
        self.ctx.bot.voice_client = self.voice
        source = Mock(title="Track @everyone")
        with patch.object(app, "load_audio_stream", return_value=source) as load, \
             patch.object(app, "prepare_playback", new_callable=AsyncMock):
            await self.invoke_command("play", query="https://youtu.be/video")
        load.assert_called_once_with("https://youtu.be/video")
        self.assertEqual(self.voice.play.call_args.kwargs["signal_type"], "music")
        self.assertIn("Track @everyone", self.ctx.send.await_args.args[0])
        self.assertFalse(self.ctx.send.await_args.kwargs["allowed_mentions"].everyone)

    async def test_pause_resume_and_skip_control_current_playback(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.is_playing.return_value = True
        await self.invoke_command("pause")
        self.voice.pause.assert_called_once_with()
        self.voice.is_playing.return_value = False
        self.voice.is_paused.return_value = True
        with patch.object(app, "prepare_playback", new_callable=AsyncMock) as prepare:
            await self.invoke_command("resume")
        prepare.assert_awaited_once_with(self.ctx, self.voice)
        self.voice.resume.assert_called_once_with()
        await self.invoke_command("skip")
        self.voice.stop.assert_called_once_with()

    async def test_playback_cleans_prepared_audio_when_connection_changes(self):
        self.ctx.bot.voice_client = self.voice
        source = Mock()

        async def prepare_source(loader):
            self.ctx.bot.voice_client = None
            return loader()

        with patch.object(app.asyncio, "to_thread", side_effect=prepare_source):
            with self.assertRaisesRegex(ValueError, "voice connection changed"):
                await app.start_playback(self.ctx, lambda: source, signal_type="music", busy_message="Busy")
        source.cleanup.assert_called_once_with()
        self.voice.play.assert_not_called()
        self.assertFalse(app.preparing_playback)

    async def test_prepare_playback_restores_account_volume_and_private_call_mute(self):
        entry = {"volume": 0, "muted": True, "unknown_field": 1}
        payload = {"audio_context_settings": {"user": {"1": entry}}}
        self.ctx.bot.settings = Mock(
            user_audio_settings=[SimpleNamespace(user_id=1, volume=0, muted=True)],
        )
        self.ctx.bot.settings.to_dict.return_value = payload
        self.ctx.bot.settings.dict_to_base64.return_value = "encoded-settings"
        self.ctx.bot.http = SimpleNamespace(edit_proto_settings=AsyncMock())
        self.ctx.bot.change_voice_state = AsyncMock()
        self.ctx.bot.user.voice = SimpleNamespace(self_mute=True, self_deaf=False)
        await app.prepare_playback(self.ctx, self.voice)
        restored = payload["audio_context_settings"]["user"]["1"]
        self.assertEqual(restored["volume"], 100.0)
        self.assertFalse(restored["muted"])
        self.assertEqual(restored["unknown_field"], 1)
        self.ctx.bot.http.edit_proto_settings.assert_awaited_once_with(1, "encoded-settings")
        self.ctx.bot.change_voice_state.assert_awaited_once_with(
            channel=self.voice.channel, self_mute=False, self_deaf=False,
        )

    async def test_record_prepares_model_and_starts_session_with_options(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.start_recording.return_value = SimpleNamespace(
            directory=Path("test-session"), streams=SimpleNamespace(max_streams=1),
        )
        with patch.object(app, "prepare_model", return_value="rocm:0") as prepare:
            await self.invoke_command("record", model="Tiny --language=Spanish --vad")
        prepare.assert_called_once_with("tiny")
        self.voice.start_recording.assert_called_once_with("tiny", language="es", vad=True)
        self.assertEqual(app.last_recorded_channel, {10: 10})
        self.assertFalse(app.preparing_recording)
        self.assertIn("`rocm:0`", self.ctx.send.await_args.args[0])

    async def test_record_rejects_incompatible_language_without_preparing_model(self):
        with patch.object(app, "prepare_model") as prepare:
            await self.invoke_command("record", model="tiny.en --language es")
        prepare.assert_not_called()
        self.assertIn("English-only", self.ctx.send.await_args.args[0])

    async def test_audio_only_record_bypasses_whisper_and_reports_wav_output(self):
        self.ctx.bot.voice_client = self.voice
        session = SimpleNamespace(directory=Path("audio-session"), channel_id=10, audio_only=True, wav_dropped_bytes=0)
        self.voice.start_recording.return_value = session
        with patch.object(app, "prepare_model") as prepare:
            await self.invoke_command("record", model="--audio-only --vad")
            self.assertIn("without other options", self.ctx.send.await_args.args[0])
            self.voice.start_recording.assert_not_called()
            await self.invoke_command("record", model="--audio-only")
        prepare.assert_not_called()
        self.voice.start_recording.assert_called_once_with(None, language=None, vad=False)
        self.assertIn("Per-speaker WAVs: `audio-session`", self.ctx.send.await_args.args[0])

        self.voice.recording = session
        with patch.object(app, "transcript_tail") as tail:
            await self.invoke_command("log", 3)
        tail.assert_not_called()
        self.assertIn("has no transcript", self.ctx.send.await_args.args[0])
        finishing = asyncio.get_running_loop().create_future()
        finishing.set_result(None)
        self.voice.stop_recording.return_value = finishing
        await self.invoke_command("stop")
        self.assertIn("WAV tracks: `audio-session`", self.ctx.send.await_args.args[0])

    async def test_stop_cancels_pending_recording_before_model_finishes(self):
        self.ctx.bot.voice_client = self.voice
        preparing = asyncio.Event()
        finish_load = asyncio.Event()

        async def prepare_model(func, name):
            preparing.set()
            await finish_load.wait()
            return "cpu"

        with patch.object(app.asyncio, "to_thread", side_effect=prepare_model):
            task = asyncio.create_task(self.invoke_command("record"))
            try:
                await asyncio.wait_for(preparing.wait(), 2)
                await self.invoke_command("stop")
            finally:
                finish_load.set()
                await asyncio.wait_for(task, 2)
        self.voice.start_recording.assert_not_called()
        self.ctx.send.assert_awaited_once_with("Cancelled the pending recording.")
        self.assertFalse(app.preparing_recording)

    async def test_stop_reports_saved_transcript_after_finalization(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.recording = SimpleNamespace(
            directory=Path("test-session"), audio_only=False, wav_dropped_bytes=0,
        )
        finishing = asyncio.get_running_loop().create_future()
        finishing.set_result(None)
        self.voice.stop_recording.return_value = finishing
        await self.invoke_command("stop")
        self.voice.stop_recording.assert_called_once_with()
        self.assertIn("test-session/transcript.txt", self.ctx.send.await_args.args[0])

    async def test_vad_updates_current_recording_and_next_default(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.recording = Mock(vad=False, audio_only=False)
        await self.invoke_command("vad")
        self.voice.recording.set_vad.assert_called_once_with(True)
        self.assertTrue(app.vad_default)
        self.ctx.send.assert_awaited_once_with("VAD on for the current recording.")

    async def test_public_transcripts_ignore_owner_remote_history(self):
        self.ctx.author = SimpleNamespace(id=2)
        app.last_recorded_channel[10] = 42
        for command in ("log", "rolling"):
            with self.subTest(command=command), patch.object(app, "transcript_tail", return_value=None) as tail:
                await self.invoke_command(command, 3)
                tail.assert_called_once_with(10, 3, None)

    async def test_log_uses_last_remote_channel_and_suppresses_mentions(self):
        app.last_recorded_channel[10] = 42
        with patch.object(app, "transcript_tail", return_value="text @everyone") as tail:
            await self.invoke_command("log", 3)
        tail.assert_called_once_with(42, 3, None)
        self.assertEqual(self.ctx.send.await_args.args[0], "Transcript:\ntext @everyone")
        self.assertFalse(self.ctx.send.await_args.kwargs["allowed_mentions"].everyone)

    async def test_log_attaches_text_when_discord_utf16_limit_is_exceeded(self):
        text = "🎶" * 1000
        with patch.object(app, "transcript_tail", return_value=text):
            await self.invoke_command("log", 1)
        attachment = self.ctx.send.await_args.kwargs["file"]
        self.addCleanup(attachment.close)
        self.assertEqual(attachment.filename, "transcript.txt")
        self.assertEqual(attachment.fp.read(), text.encode())

    async def test_rolling_keeps_updates_written_while_sending_and_draining(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(config, "settings", config.Settings(recordings_dir=root)))
        self.enterContext(patch.object(transcription, "get_stream_pool", return_value=Mock(max_streams=1)))
        recording = transcription.Recording(self.ctx.channel, "tiny")
        self.addAsyncCleanup(recording.finish)
        recording.echo_transcript = False
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.rolling_tasks = {}
        self.voice.recording = recording
        message = SimpleNamespace(edit=AsyncMock())
        edited = asyncio.Event()
        message.edit.side_effect = lambda **kwargs: edited.set()

        async def send(content, **kwargs):
            recording._submit_write(recording._write_line, "During send @everyone")
            await asyncio.gather(*recording.pending_writes)
            return message

        self.ctx.send.side_effect = send
        with patch.object(app, "transcript_tail", wraps=app.transcript_tail) as tail:
            await self.invoke_command("rolling")
            tail.assert_called_with(10, 15, recording.transcript_path)
        self.assertIn("No transcription lines yet", self.ctx.send.await_args.args[0])
        self.assertIsNone(self.ctx.send.await_args.kwargs["delete_after"])
        task = self.ctx.bot.rolling_tasks[10]
        try:
            await asyncio.wait_for(edited.wait(), 2)
            self.assertIn("During send @everyone", message.edit.await_args.kwargs["content"])
            self.assertFalse(message.edit.await_args.kwargs["allowed_mentions"].everyone)
            recording._submit_write(recording._write_line, "Final transcription")
            await recording.finish()
            await asyncio.wait_for(task, 2)
            self.assertTrue(message.edit.await_args.kwargs["content"].endswith("Final transcription"))
            self.assertFalse(self.ctx.bot.rolling_tasks)
            self.ctx.send.assert_awaited_once()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def test_rolling_preserves_newest_lines_within_discord_utf16_limit(self):
        text = "🎶" * 1000
        self.assertEqual(app.rolling_content(f"{text}\nnewest"), "Rolling transcript:\nnewest")
        self.assertLessEqual(len(app.rolling_content(text).encode("utf-16-le")), 4000)

    async def test_gpu_reports_status_without_voice_connection(self):
        with patch.object(app, "gpu_status", return_value="ROCm available") as status:
            await self.invoke_command("gpu")
        status.assert_called_once_with()
        self.assertEqual(self.ctx.send.await_args.args[0], "ROCm available")
        self.assertFalse(self.ctx.send.await_args.kwargs["allowed_mentions"].everyone)

    async def test_record_reports_missing_opus_before_starting_session(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.start_recording.side_effect = app.RecordingUnavailable(
            "Opus decoding is unavailable. Install libopus."
        )
        await self.invoke_command("record", model="--audio-only")
        self.assertIn("Opus decoding is unavailable", self.ctx.send.await_args.args[0])
        self.assertFalse(app.preparing_recording)

    async def test_voice_lifecycle_locks_are_reused_and_released(self):
        guild = SimpleNamespace(id=7)
        with patch.object(app, "_voice_locks", WeakValueDictionary()):
            first = app.voice_lifecycle_lock(guild=guild)
            second = app.voice_lifecycle_lock(guild=guild)
            self.assertIs(first, second)
            self.assertEqual(len(app._voice_locks), 1)
            entry = next(iter(app._voice_locks.values()))
            reference = weakref.ref(entry)
            del first, second, entry
            gc.collect()
            self.assertIsNone(reference())
            self.assertEqual(len(app._voice_locks), 0)

    async def test_stalled_disconnect_does_not_block_another_guild(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def disconnect(*args, **kwargs):
            started.set()
            await release.wait()

        guild_a, guild_b = SimpleNamespace(id=1), SimpleNamespace(id=2)
        voice_a = Mock(guild=guild_a, channel=SimpleNamespace(id=10, guild=guild_a), recording=None, finishing=None)
        voice_b = Mock(guild=guild_b, channel=SimpleNamespace(id=20, guild=guild_b), recording=None, finishing=None)
        voice_a.disconnect = AsyncMock(side_effect=disconnect)
        voice_b.is_playing.return_value = True
        bot = SimpleNamespace(user=self.ctx.author, voice_client=None, voice_clients=[])
        ctx_a = SimpleNamespace(
            author=self.ctx.author, bot=bot, guild=guild_a, voice_client=voice_a,
            channel=SimpleNamespace(id=10, guild=guild_a), send=AsyncMock(),
        )
        ctx_b = SimpleNamespace(
            author=self.ctx.author, bot=bot, guild=guild_b, voice_client=voice_b,
            channel=SimpleNamespace(id=20, guild=guild_b), send=AsyncMock(),
        )
        leaving = asyncio.create_task(app.leave.callback(ctx_a))
        try:
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.wait_for(app.pause.callback(ctx_b), 1)
        finally:
            release.set()
            await asyncio.wait_for(leaving, 1)
        voice_b.pause.assert_called_once()
        self.assertIn("Disconnected from voice", ctx_a.send.await_args.args[0])

    async def test_models_lists_only_names_returned_by_active_backend(self):
        with patch.object(app, "recording_models", return_value=["tiny", "base"]):
            await self.invoke_command("models")
        reply = self.ctx.send.await_args.args[0]
        self.assertIn("Whisper models (2)", reply)
        self.assertIn("- `tiny`", reply)
        self.assertIn("- `base`", reply)

    async def test_diagnostics_reports_missing_tools_and_routed_recording_status(self):
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.voice_clients = [self.voice]
        self.ctx.bot.is_ready = lambda: True
        self.ctx.bot.latency = 0.125
        self.voice.latency = float("inf")
        self.voice.recording = Mock()
        self.voice.recording.diagnostics.return_value = ["RTP: 8 decoded"]
        with patch.object(app.shutil, "which", return_value=None), \
             patch.object(discord.opus, "is_loaded", return_value=False):
            await self.invoke_command("diagnostics")
        reply = self.ctx.send.await_args.args[0]
        for text in ("Ready · 125 ms", "FFmpeg missing from PATH", "channel ID `10`",
                     "Voice latency:** unavailable", "RTP: 8 decoded"):
            self.assertIn(text, reply)

    async def test_command_error_handles_timeout_and_ignores_unknown_commands(self):
        await app.on_command_error(self.ctx, commands.CommandNotFound())
        self.ctx.send.assert_not_awaited()
        self.ctx.command = app.join
        await app.on_command_error(self.ctx, commands.CommandInvokeError(TimeoutError()))
        self.ctx.send.assert_awaited_once_with("The voice operation timed out.")

    async def test_mark_requires_an_active_recording(self):
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.voice_clients = [self.voice]
        self.voice.recording = None
        await self.invoke_command("mark", label="intro")
        self.assertIn("No active recording", self.ctx.send.await_args.args[0])

    async def test_mark_reports_capture_relative_time(self):
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.voice_clients = [self.voice]
        self.voice.recording = Mock(directory=SimpleNamespace(name="session"))
        self.voice.recording.mark.return_value = {"label": "intro", "time": 65.2}
        await self.invoke_command("mark", label=" intro ")
        self.voice.recording.mark.assert_called_once_with(" intro ")
        self.assertIn("00:01:05", self.ctx.send.await_args.args[0])
        self.assertIn("intro", self.ctx.send.await_args.args[0])

    async def test_export_attaches_vtt_for_a_session_id(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        session = root / "20260101T000000Z-10-abc"
        session.mkdir()
        (session / "transcript.txt").write_text("User (1): hello\n", encoding="utf-8")
        (session / "segments.jsonl").write_text(
            '{"start": 0, "end": 1, "speaker": 1, "name": "User", "text": "hello"}\n',
            encoding="utf-8",
        )
        with patch.object(config, "settings", config.Settings(recordings_dir=root)):
            await self.invoke_command("export", args=f"{session.name} vtt")
        attachment = self.ctx.send.await_args.kwargs["file"]
        self.addCleanup(attachment.close)
        self.assertEqual(attachment.filename, "transcript.vtt")
        self.assertIn("WEBVTT", attachment.fp.read().decode())
        self.assertTrue((session / "transcript.vtt").is_file())

    async def test_export_keeps_other_channels_local_for_archived_and_active_sessions(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        session = root / "20260101T000000Z-17-abc"
        session.mkdir()
        (session / "transcript.txt").touch()
        (session / "segments.jsonl").write_text(
            '{"start": 0, "end": 1, "text": "private transcript"}\n', encoding="utf-8",
        )
        self.voice.channel = SimpleNamespace(id=17)
        self.voice.recording = SimpleNamespace(directory=session, channel_id=17)
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.voice_clients = [self.voice]
        with patch.object(config, "settings", config.Settings(recordings_dir=root)):
            for args in (session.name + " srt", "srt"):
                with self.subTest(args=args):
                    await self.invoke_command("export", args=args)
                    reply = self.ctx.send.await_args
                    self.assertEqual(reply.kwargs, {})
                    self.assertIn("Saved **transcript.srt** locally", reply.args[0])
                    path = session / "transcript.srt"
                    self.assertIn("private transcript", path.read_text(encoding="utf-8"))
                    path.unlink()

    async def test_retranscribe_refuses_the_active_recording(self):
        self.ctx.bot.voice_client = self.voice
        self.ctx.bot.voice_clients = [self.voice]
        self.voice.recording = SimpleNamespace(directory=Path("session"))
        await self.invoke_command("retranscribe")
        self.assertIn("Stop the active recording", self.ctx.send.await_args.args[0])

    async def test_retranscribe_rejects_invalid_time_range_with_usage(self):
        await self.invoke_command("retranscribe", args="session --from 2:00 --to 1:00")
        self.assertIn("Invalid retranscription options", self.ctx.send.await_args.args[0])
        self.assertIn("--from TIME", self.ctx.send.await_args.args[0])

    async def test_sessions_show_prints_a_gap_timeline_separately(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        session = root / "20260101T000000Z-17-abc"
        session.mkdir()
        (session / "transcript.txt").write_text("User (42): hello\n", encoding="utf-8")
        (session / "status").write_text("complete\n", encoding="ascii")
        older = [
            marker
            for index in range(50)
            for marker in (
                {"time": index, "kind": "gap", "speaker": 43, "packets": 1},
                {"time": index, "kind": "mark", "label": f"old bookmark {index}"},
            )
        ]
        (session / "markers.jsonl").write_text(
            "\n".join(json.dumps(record) for record in (*older,
                {"time": 2.0, "kind": "gap", "speaker": 42, "packets": 9,
                 "label": "9 packet(s) missing"},
                {"time": 1.0, "kind": "mark", "label": "intro"},
            )) + "\n",
            encoding="utf-8",
        )
        ctx = object.__new__(app.TerminalContext)
        ctx.send = AsyncMock()
        with patch.object(config, "settings", config.Settings(recordings_dir=root)):
            await app.sessions.callback(ctx, args=f"show {session.name}")
        output = ctx.send.await_args.args[0]
        self.assertIn("**Gap timeline:** 51 event(s) · 59 packet(s) missing", output)
        self.assertEqual(output.count("user 43 · 1 packet(s) missing"), 49)
        self.assertEqual(output.count("mark: old bookmark "), 49)
        self.assertNotIn("mark: old bookmark 0", output)
        self.assertIn("[00:00:02] user 42 · 9 packet(s) missing", output)
        self.assertIn("**Timeline**", output)
        self.assertIn("[00:00:01] mark: intro", output)
        self.assertNotIn("[00:00:02] gap", output)
