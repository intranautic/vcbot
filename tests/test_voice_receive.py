import struct
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from nacl.secret import Aead

from vcbot import transcription


class VoiceReceiveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.recording = SimpleNamespace(rtp_received=0, rtp_decoded=0, rtp_errors=0, pause_seconds=1, chunk_bytes=100)
        self.speaker = transcription.Speaker(user_id=42, decoder=Mock())
        self.speaker.decoder.decode.return_value = b"\x01\x02\x03\x04"
        self.speaker.last_audio = 9.9
        self.voice = SimpleNamespace(
            recording=self.recording, speakers={7: self.speaker}, is_connected=lambda: True,
            secret_key=bytes(range(32)), _rtp_key=None, _rtp_cipher=None,
            _connection=SimpleNamespace(dave_session=None, dave_protocol_version=0),
            loop=Mock(), _flush=Mock(), _decode=Mock(),
        )
        self.voice.loop.time.return_value = 10

    def make_packet(self, sequence):
        header = struct.pack(">BBHII", 0x80, 120, sequence, 960, 7)
        counter = sequence.to_bytes(4, "big")
        nonce = counter + transcription.RTP_NONCE_SUFFIX
        ciphertext = Aead(self.voice.secret_key).encrypt(b"opus", header, nonce).ciphertext
        return header + ciphertext + counter

    def decode(self, packet):
        transcription.TranscribingVoiceClient._decode(self.voice, self.recording, packet)

    async def test_udp_callback_hands_only_voice_rtp_to_event_loop(self):
        packet = self.make_packet(1)
        for value in (b"short", bytes([0, 120]) + packet[2:], bytes([0x80, 121]) + packet[2:], packet):
            transcription.TranscribingVoiceClient._receive(self.voice, value)
        self.voice.loop.call_soon_threadsafe.assert_called_once_with(self.voice._decode, self.recording, packet)

    async def test_authenticated_packets_decode_once_and_allow_sequence_wrap(self):
        last = self.make_packet(65535)
        self.decode(last)
        self.decode(last)
        self.decode(self.make_packet(0))
        self.assertEqual(self.recording.rtp_received, 3)
        self.assertEqual(self.recording.rtp_decoded, 2)
        self.assertEqual(self.speaker.sequence, 0)
        self.assertEqual(self.speaker.pcm, b"\x01\x02\x03\x04" * 2)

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
