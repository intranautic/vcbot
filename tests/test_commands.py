import asyncio
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from weakref import WeakValueDictionary

import discord
from discord.ext import commands

from vcbot import config, main as app


class CommandRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_owner_has_normal_prefix_and_other_users_can_only_mention_tts(self):
        client = SimpleNamespace(user=SimpleNamespace(id=123))
        with patch.object(app, "COMMAND_PREFIX", "!?"):
            for author, text, expected in (
                (123, "!?record", "!?"),
                (456, "!?tts hello", []),
                (456, "<@123> !?tts hello", "<@123> !?"),
                (456, "<@!123>!?tts", "<@!123>!?"),
                (456, "<@123> !?ttsx", []),
                (456, "<@123> !?record", []),
                (456, "<@321> !?tts hello", []),
            ):
                with self.subTest(author=author, text=text):
                    message = SimpleNamespace(author=SimpleNamespace(id=author), content=text)
                    self.assertEqual(app.command_prefix(client, message), expected)

    async def test_ephemeral_context_supplies_default_but_respects_override(self):
        with patch.object(config, "settings", config.Settings(reply_delete_after=9)), \
             patch.object(commands.Context, "send", new_callable=AsyncMock) as send:
            await app.EphemeralContext.send(object.__new__(app.EphemeralContext), "default")
            await app.EphemeralContext.send(object.__new__(app.EphemeralContext), "keep", delete_after=None)
        self.assertEqual([call.kwargs["delete_after"] for call in send.await_args_list], [9, None])

    async def test_private_voice_is_scoped_to_the_current_conversation(self):
        user = SimpleNamespace(id=1)
        voice = SimpleNamespace(channel=SimpleNamespace(id=10))
        ctx = SimpleNamespace(author=user, bot=SimpleNamespace(user=user, voice_client=voice),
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


class CommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        settings = config.Settings()
        self.enterContext(patch.object(config, "settings", settings))
        self.enterContext(patch.multiple(
            app, voice_lock=asyncio.Lock(), COMMAND_PREFIX=settings.prefix, preparing_playback=set(),
            preparing_recording={}, last_recorded_channel={}, remote_voice_clients=WeakValueDictionary(),
            vad_default=False,
        ))
        author = SimpleNamespace(id=1)
        self.ctx = SimpleNamespace(author=author, bot=SimpleNamespace(user=author, voice_client=None),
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
        self.voice.recording = SimpleNamespace(directory=Path("test-session"))
        finishing = asyncio.get_running_loop().create_future()
        finishing.set_result(None)
        self.voice.stop_recording.return_value = finishing
        await self.invoke_command("stop")
        self.voice.stop_recording.assert_called_once_with()
        self.assertIn("test-session/transcript.txt", self.ctx.send.await_args.args[0])

    async def test_vad_updates_current_recording_and_next_default(self):
        self.ctx.bot.voice_client = self.voice
        self.voice.recording = Mock(vad=False)
        await self.invoke_command("vad")
        self.voice.recording.set_vad.assert_called_once_with(True)
        self.assertTrue(app.vad_default)
        self.ctx.send.assert_awaited_once_with("VAD on for the current recording.")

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

    async def test_gpu_reports_status_without_voice_connection(self):
        with patch.object(app, "gpu_status", return_value="ROCm available") as status:
            await self.invoke_command("gpu")
        status.assert_called_once_with()
        self.assertEqual(self.ctx.send.await_args.args[0], "ROCm available")
        self.assertFalse(self.ctx.send.await_args.kwargs["allowed_mentions"].everyone)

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
