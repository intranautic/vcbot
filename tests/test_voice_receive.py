import struct
import threading
import unittest
from collections import deque
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import discord
from nacl.secret import Aead

from vcbot import transcription


class VoiceReceiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.recording = SimpleNamespace(
            rtp_received=0, rtp_decoded=0, rtp_errors=0, rtp_lost=0, rtp_late=0,
            rtp_reordered=0, rtp_duplicates=0, rtp_dispatch_dropped=0, pause_seconds=1, chunk_bytes=100,
            last_decoded_at=None,
            excluded=set(), resumed_at={}, save_chunk=Mock(), ready_to_push=Mock(return_value=False),
            add_marker=Mock(), channel_id=17, started_at=9,
        )
        self.speaker = transcription.Speaker(user_id=42, decoder=Mock())
        self.speaker.decoder.decode.return_value = b"\x01\x02\x03\x04"
        self.speaker.last_audio = 9.9
        self.voice = SimpleNamespace(
            recording=self.recording, speakers={7: self.speaker}, is_connected=lambda: True,
            secret_key=bytes(range(32)), _rtp_key=None, _rtp_cipher=None,
            _connection=SimpleNamespace(dave_session=None, dave_protocol_version=0),
            loop=Mock(), _flush=Mock(), _decode=Mock(),
            _pending_packets=deque(maxlen=transcription.RTP_DISPATCH_BACKLOG),
            _unmapped_packets=deque(maxlen=transcription.RTP_SPEAKER_BACKLOG),
            _voice_ready_at=float("-inf"),
            _packet_drain_scheduled=False,
            _packet_lock=threading.Lock(),
            channel=SimpleNamespace(id=17),
        )
        for name in (
            "_accept_frame", "_decode_frame", "_release_contiguous", "_release_buffered",
            "_release_jitter", "_reset_jitter", "_drain_jitter", "_retire_speaker",
            "_report_gap", "_decode_packets", "_replay_speaker_packets",
        ):
            setattr(self.voice, name, partial(getattr(transcription.TranscribingVoiceClient, name), self.voice))
        for name in ("_record_level", "_prune_levels", "_clear_levels"):
            setattr(self.voice, name, getattr(transcription.TranscribingVoiceClient, name))
        self.voice._cancel_jitter_timer = transcription.TranscribingVoiceClient._cancel_jitter_timer
        self.voice.loop.time.return_value = 10

    def make_packet(self, sequence, payload=b"opus"):
        header = struct.pack(">BBHII", 0x80, 120, sequence, 960, 7)
        counter = sequence.to_bytes(4, "big")
        nonce = counter + transcription.RTP_NONCE_SUFFIX
        ciphertext = Aead(self.voice.secret_key).encrypt(payload, header, nonce).ciphertext
        return header + ciphertext + counter

    def decode(self, packet):
        transcription.TranscribingVoiceClient._decode(self.voice, self.recording, packet, self.voice.loop.time())

    async def test_udp_callback_hands_only_voice_rtp_to_event_loop(self):
        packet = self.make_packet(1)
        for value in (b"short", bytes([0, 120]) + packet[2:], bytes([0x80, 121]) + packet[2:], packet):
            transcription.TranscribingVoiceClient._receive(self.voice, value)
        (callback,) = self.voice.loop.call_soon_threadsafe.call_args.args
        self.voice.loop.call_soon_threadsafe.assert_called_once()
        callback()
        self.voice._decode.assert_called_once_with(self.recording, packet, 10)

    async def test_burst_handoff_preserves_order_and_accepts_arrivals_during_decode(self):
        packets = [self.make_packet(i) for i in range(transcription.RTP_DISPATCH_BATCH + 3)]
        receive = partial(transcription.TranscribingVoiceClient._receive, self.voice)

        def receive_during_decode(recording, packet, received_at):
            if packet == packets[0]:
                receive(packets[-1])

        for packet in packets[:-1]:
            receive(packet)

        schedule = self.voice.loop.call_soon_threadsafe
        self.voice._decode.side_effect = receive_during_decode
        (drain,) = schedule.call_args.args
        drain()

        schedule.assert_called_once()
        self.assertEqual(self.voice._decode.call_count, transcription.RTP_DISPATCH_BATCH)
        self.voice.loop.call_soon.assert_called_once()
        (continue_drain,) = self.voice.loop.call_soon.call_args.args
        continue_drain()
        self.assertEqual([call.args[1] for call in self.voice._decode.call_args_list], packets)

        receive(packets[0])
        self.assertEqual(schedule.call_count, 2)

    async def test_overloaded_handoff_keeps_only_the_newest_packets(self):
        self.voice._pending_packets = deque(maxlen=transcription.RTP_DISPATCH_BATCH)
        packets = [self.make_packet(i) for i in range(transcription.RTP_DISPATCH_BATCH + 3)]
        for packet in packets:
            transcription.TranscribingVoiceClient._receive(self.voice, packet)

        schedule = self.voice.loop.call_soon_threadsafe
        schedule.assert_called_once()
        (drain,) = schedule.call_args.args
        drain()
        self.assertEqual([call.args[1] for call in self.voice._decode.call_args_list], packets[3:])
        self.assertEqual(self.recording.rtp_dispatch_dropped, 3)
        self.voice.loop.call_soon.assert_not_called()

    async def test_ready_starts_one_udp_listener_and_idle_packets_are_discarded(self):
        client = transcription.TranscribingVoiceClient
        self.voice.recording = None
        self.voice._clear_speakers = Mock()
        self.voice._connection.add_socket_listener = Mock()
        self.voice._receive = Mock()
        self.voice._receiving = False
        ws = SimpleNamespace(READY=2)
        for _ in range(2):
            await client._voice_event(self.voice, ws, {"op": ws.READY, "d": {}})
            client._receive(self.voice, self.make_packet(1))
        self.voice._connection.add_socket_listener.assert_called_once_with(self.voice._receive)
        self.voice.loop.call_soon_threadsafe.assert_not_called()

    async def test_queued_packet_cannot_cross_recording_or_channel_boundary(self):
        client = transcription.TranscribingVoiceClient
        packet = self.make_packet(1)
        client._decode(self.voice, self.recording, packet, 8.99)
        self.voice.channel.id = 18
        self.decode(packet)
        self.assertEqual(self.recording.rtp_received, 0)

    async def test_packet_before_speaking_is_authenticated_and_decoded_once(self):
        self.voice.speakers.clear()
        self.voice._decode = partial(transcription.TranscribingVoiceClient._decode, self.voice)
        self.decode(self.make_packet(1))
        self.assertEqual(self.recording.rtp_decoded, 0)
        ws = SimpleNamespace(READY=2, SPEAKING=5)
        speaking = {"op": ws.SPEAKING, "d": {"ssrc": 7, "user_id": "42"}}
        with patch.object(transcription, "_recording_decoder", return_value=self.speaker.decoder):
            await transcription.TranscribingVoiceClient._voice_event(self.voice, ws, speaking)
            await transcription.TranscribingVoiceClient._voice_event(self.voice, ws, speaking)
        self.assertEqual(self.recording.rtp_received, 1)
        self.assertEqual(self.recording.rtp_decoded, 1)
        self.speaker.decoder.decode.assert_called_once_with(b"opus")
        self.assertFalse(self.voice._unmapped_packets)

    async def test_unmapped_packets_are_bounded_and_expire_before_replay(self):
        self.voice.speakers.clear()
        capacity = transcription.RTP_SPEAKER_BACKLOG
        for sequence in range(capacity + 1):
            self.decode(self.make_packet(sequence))
        self.assertEqual(len(self.voice._unmapped_packets), capacity)
        self.assertEqual(self.voice._unmapped_packets[0][2], self.make_packet(1))
        self.voice.loop.time.return_value += 1
        self.voice._replay_speaker_packets(7)
        self.voice._decode.assert_not_called()
        self.assertFalse(self.voice._unmapped_packets)

    async def test_ready_clears_packets_from_the_previous_connection(self):
        self.voice.speakers.clear()
        self.voice._clear_speakers = Mock()
        self.voice._receiving = True
        packet = self.make_packet(1)
        self.decode(packet)
        transcription.TranscribingVoiceClient._receive(self.voice, packet)
        ws = SimpleNamespace(READY=2)
        await transcription.TranscribingVoiceClient._voice_event(self.voice, ws, {"op": ws.READY, "d": {}})
        self.assertFalse(self.voice._unmapped_packets)
        self.assertFalse(self.voice._pending_packets)
        self.voice._decode_packets()
        self.voice._decode.assert_not_called()

    async def test_own_voice_move_stops_recording_before_discord_updates_the_channel(self):
        client = transcription.TranscribingVoiceClient
        voice = object.__new__(client)
        voice.recording = self.recording
        call_order = Mock()
        voice.stop_recording = call_order.stop
        update = AsyncMock(side_effect=call_order.update)
        with patch.object(transcription.discord.VoiceClient, "on_voice_state_update", update):
            await voice.on_voice_state_update({"channel_id": "17"})
            call_order.stop.assert_not_called()
            call_order.reset_mock()
            await voice.on_voice_state_update({"channel_id": "18"})
        self.assertEqual([call[0] for call in call_order.mock_calls], ["stop", "update"])

    async def test_authenticated_packets_decode_once_and_allow_sequence_wrap(self):
        last = self.make_packet(65535)
        self.decode(last)
        self.decode(last)
        self.decode(self.make_packet(0))
        self.assertEqual(self.recording.rtp_received, 3)
        self.assertEqual(self.recording.rtp_decoded, 2)
        self.assertEqual(self.recording.rtp_duplicates, 1)
        self.assertEqual(self.speaker.sequence, 0)
        self.assertEqual(self.speaker.pcm, b"\x01\x02\x03\x04" * 2)

    async def test_ordinary_reordering_is_buffered_and_decoded_in_order(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        for sequence, at in ((100, 10), (102, 10.02), (101, 10.03)):
            self.voice.loop.time.return_value = at
            self.decode(self.make_packet(sequence, str(sequence).encode()))
        self.assertEqual(order, [b"100", b"101", b"102"])
        self.assertEqual(self.recording.rtp_decoded, 3)
        self.assertEqual(self.recording.rtp_reordered, 1)
        self.assertEqual(self.speaker.sequence, 102)
        self.assertEqual(self.speaker.last_audio, 10.03)
        self.assertEqual(self.speaker.level_at, 10.03)
        self.assertEqual(self.recording.last_decoded_at, 10.03)
        self.assertFalse(self.speaker.jitter)

    async def test_large_sequence_gap_is_reported_as_lost(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        for sequence in (100, 102, 103, 104, 105):
            self.decode(self.make_packet(sequence, str(sequence).encode()))
        self.assertEqual(order, [b"100", b"102", b"103", b"104", b"105"])
        self.assertEqual(self.recording.rtp_decoded, 5)
        self.assertEqual(self.recording.rtp_lost, 1)
        self.assertFalse(self.speaker.jitter)

    async def test_jitter_timer_releases_a_gap_without_waiting_for_more_packets(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(102, b"102"))
        self.assertEqual(order, [b"100"])
        self.voice._release_jitter(self.speaker)
        self.assertEqual(order, [b"100", b"102"])
        self.assertEqual(self.recording.rtp_lost, 1)
        self.assertEqual(self.speaker.sequence, 102)

    async def test_filling_a_gap_cancels_the_stale_jitter_timer(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(102, b"102"))
        timer = self.speaker.jitter_timer
        self.assertIsNotNone(timer)
        self.decode(self.make_packet(101, b"101"))
        self.assertEqual(order, [b"100", b"101", b"102"])
        self.assertIsNone(self.speaker.jitter_timer)
        timer.cancel.assert_called_once()
        self.assertEqual(self.recording.rtp_lost, 0)

    async def test_packet_arriving_after_timer_release_is_late_not_duplicate(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(102, b"102"))
        self.voice._release_jitter(self.speaker)
        self.decode(self.make_packet(101, b"101"))
        self.assertEqual(order, [b"100", b"102"])
        self.assertEqual(self.recording.rtp_late, 1)
        self.assertEqual(self.recording.rtp_duplicates, 0)
        self.assertEqual(self.recording.rtp_lost, 1)
        self.assertEqual(self.recording.rtp_decoded, 2)

    async def test_large_gap_is_reported_as_a_gap_marker(self):
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(110, b"110"))
        self.assertEqual(self.recording.rtp_lost, 9)
        self.recording.add_marker.assert_called_once()
        kind, label = self.recording.add_marker.call_args.args
        self.assertEqual((kind, label), ("gap", "9 packet(s) missing"))
        self.assertEqual(self.recording.add_marker.call_args.kwargs["user_id"], 42)

    async def test_small_gap_stays_out_of_the_marker_timeline(self):
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(106, b"106"))
        self.assertEqual(self.recording.rtp_lost, 5)
        self.recording.add_marker.assert_not_called()

    async def test_idle_resync_counts_held_jitter_as_lost(self):
        order = []
        self.speaker.decoder.decode.side_effect = lambda opus: (order.append(opus), b"\x01\x02\x03\x04")[1]
        self.decode(self.make_packet(100, b"100"))
        self.decode(self.make_packet(102, b"102"))
        self.assertEqual(order, [b"100"])
        self.voice.loop.time.return_value = 20
        self.decode(self.make_packet(200, b"200"))
        self.assertEqual(order, [b"100", b"200"])
        self.assertEqual(self.recording.rtp_lost, 1)
        self.assertFalse(self.speaker.jitter)
        self.assertEqual(self.speaker.sequence, 200)

    async def test_missing_opus_is_reported_before_recording_starts(self):
        voice = SimpleNamespace(recording=None, channel=SimpleNamespace(id=17))
        with patch.object(discord.opus, "Decoder", side_effect=discord.opus.OpusNotLoaded()):
            with self.assertRaisesRegex(transcription.RecordingUnavailable, "libopus"):
                transcription.TranscribingVoiceClient.start_recording(voice, "tiny")
        self.assertIsNone(voice.recording)

    async def test_runtime_opus_not_loaded_counts_as_a_decode_error(self):
        self.speaker.decoder.decode.side_effect = discord.opus.OpusNotLoaded()
        self.decode(self.make_packet(1))
        self.assertEqual(self.recording.rtp_errors, 1)
        self.assertEqual(self.recording.rtp_decoded, 0)
        self.assertEqual(self.speaker.sequence, 1)


    async def test_authentication_failure_does_not_advance_sequence(self):
        packet = bytearray(self.make_packet(5))
        packet[12] ^= 1
        self.decode(bytes(packet))
        self.assertEqual(self.recording.rtp_errors, 1)
        self.assertIsNone(self.speaker.sequence)
        self.speaker.decoder.decode.assert_not_called()
        self.decode(self.make_packet(5))
        self.assertEqual(self.recording.rtp_decoded, 1)
        self.assertEqual(self.speaker.sequence, 5)

    async def test_exclusion_flushes_existing_audio_and_drops_new_packets(self):
        client = transcription.TranscribingVoiceClient
        self.voice._flush = lambda speaker, **kwargs: client._flush(self.voice, speaker, **kwargs)
        self.decode(self.make_packet(1))
        self.assertEqual(len(self.speaker.pcm), 4)
        client.set_recording_exclusion(self.voice, 42, True)
        self.recording.save_chunk.assert_called_once()
        self.assertEqual(self.recording.save_chunk.call_args.args[1], b"\x01\x02\x03\x04")
        self.assertFalse(self.speaker.recent_audio)
        self.decode(self.make_packet(2))
        client._flush(self.voice, self.speaker, force=True)
        self.recording.save_chunk.assert_called_once()
        self.assertFalse(self.speaker.pcm)
        self.assertEqual(self.recording.rtp_decoded, 1)
        self.voice.loop.time.return_value = 11
        client.set_recording_exclusion(self.voice, 42, False)
        client._decode(self.voice, self.recording, self.make_packet(3), 10.5)
        self.assertEqual(self.recording.rtp_decoded, 1)
        self.speaker.decoder = Mock()
        self.speaker.decoder.decode.return_value = b"\x01\x02\x03\x04"
        self.decode(self.make_packet(4))
        self.assertEqual(self.recording.rtp_decoded, 2)

    async def test_resumed_speech_preserves_pause_boundary_while_inference_is_busy(self):
        client = transcription.TranscribingVoiceClient
        self.voice._flush = lambda speaker, **kwargs: client._flush(self.voice, speaker, **kwargs)
        self.recording.stream_busy = Mock(return_value=True)
        self.decode(self.make_packet(1))
        self.voice.loop.time.return_value = 12
        self.decode(self.make_packet(2))
        self.recording.save_chunk.assert_called_once_with(
            42, bytearray(b"\x01\x02\x03\x04"), endpoint=True, captured_at=10,
        )
        self.assertEqual(self.speaker.buffer_started, 12)
        self.assertEqual(self.speaker.pcm, b"\x01\x02\x03\x04")

    async def test_level_window_keeps_quiet_audio_distinct_from_missing_audio(self):
        self.speaker.recent_audio.extend(((3, b"\x00\x80" * 2), (9, b"\x00\x00" * 2)))
        self.voice.speakers[8] = transcription.Speaker(user_id=43)
        snapshot = transcription.TranscribingVoiceClient.level_snapshot(self.voice, 10)
        self.assertEqual(set(snapshot), {42, 43})
        self.assertEqual(snapshot[42].packets, ((9, b"\x00\x00" * 2),))
        self.assertEqual(snapshot[42].peak, 0)
        self.assertEqual(snapshot[43].packets, ())
        peak, speech = transcription.input_level([snapshot[42].packets[0][1]], False)
        self.assertEqual(peak, 0)
        self.assertFalse(speech)
        self.assertEqual(transcription.input_level([b"\x00\x80" * 2], False), (1, False))

    async def test_rolling_peak_outlives_the_short_vad_ring(self):
        client = transcription.TranscribingVoiceClient
        for index in range(60):
            client._record_level(self.speaker, index * transcription.LEVEL_PACKET_SECONDS, b"\x00\x40" * 2)
        snapshot = client.level_snapshot(self.voice, 1.2)
        self.assertEqual(len(snapshot[42].packets), transcription.LEVEL_RING_PACKETS)
        self.assertAlmostEqual(snapshot[42].peak, 0.5)
        self.assertEqual(snapshot[42].updated_at, 59 * transcription.LEVEL_PACKET_SECONDS)
        peak_only = client.level_snapshot(self.voice, 1.2, include_packets=False)
        self.assertEqual(peak_only[42], transcription.LevelWindow(snapshot[42].peak, snapshot[42].updated_at, ()))
        self.assertEqual(len(self.speaker.recent_audio), transcription.LEVEL_RING_PACKETS)
        stale = client.level_snapshot(self.voice, 7.0)
        self.assertEqual(stale[42].peak, 0)
        self.assertEqual(stale[42].packets, ())

    async def test_speaking_disconnect_flushes_all_streams_owned_by_user(self):
        self.voice.speakers[8] = transcription.Speaker(user_id=42)
        other = transcription.Speaker(user_id=43)
        self.voice.speakers[9] = other
        ws = SimpleNamespace(READY=2, SPEAKING=5, CLIENT_DISCONNECT=13)
        await transcription.TranscribingVoiceClient._voice_event(
            self.voice, ws, {"op": ws.CLIENT_DISCONNECT, "d": {"user_id": "42"}},
        )
        self.assertEqual(self.voice.speakers, {9: other})
        self.assertEqual(self.voice._flush.call_count, 2)
        self.assertTrue(all(call.kwargs == {"force": True} for call in self.voice._flush.call_args_list))

    async def test_new_ssrc_for_same_user_retires_the_stale_stream(self):
        stale = self.speaker
        stale.sequence = 100
        stale.recent_audio.append((9.5, b"\x01\x02"))
        self.voice.speakers[7] = stale
        ws = SimpleNamespace(READY=2, SPEAKING=5, CLIENT_DISCONNECT=13)
        await transcription.TranscribingVoiceClient._voice_event(
            self.voice, ws, {"op": ws.SPEAKING, "d": {"ssrc": "8", "user_id": "42"}},
        )
        self.assertNotIn(7, self.voice.speakers)
        replacement = self.voice.speakers[8]
        self.assertEqual(replacement.user_id, 42)
        self.assertIsNone(stale.decoder)
        self.assertFalse(stale.recent_audio)
        self.assertIsNone(stale.sequence)
        self.voice._flush.assert_called_once_with(stale, force=True)
