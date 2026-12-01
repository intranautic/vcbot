# Reference documentation

Fetched digests of the upstream documentation this project depends on, plus the
contracts that are **not** written down anywhere upstream and therefore had to be
recovered from source. Versions the notes below describe:

| package | version |
| --- | --- |
| discord.py-self | 2.1.0 |
| faster-whisper | 1.2.1 |
| ctranslate2 | 4.9.1 |
| davey | 0.1.0 |
| PyNaCl | 1.5.0 |

Sources:

- https://discordpy-self.readthedocs.io/en/latest/
- https://deepwiki.com/dolfies/discord.py-self
- https://deepwiki.com/ufal/whisper_streaming
- https://github.com/SYSTRAN/faster-whisper
- https://deepwiki.com/dolfies/discord-native-voice

Reading them locally: `source .venv/bin/activate` is broken in this worktree (the
venv is uv-managed CPython 3.13, `python` on PATH is 3.14, so activation silently
does nothing). Use `.venv/bin/python` directly, and use `inspect.signature` on the
installed packages — for the receive path it is more authoritative than the docs.

---

## discord.py-self

**What it covers.** Client/gateway/HTTP, data models, command framework, and a
Voice System section split into *Voice Clients and Connection*, *Audio Players and
Sources*, *Opus Encoding*, *Voice Encryption*. It is a playback-oriented API doc:
everything about voice is about **sending**.

**What matters here.** `VoiceClient.supported_modes` is the class-level tuple the
client offers during negotiation. Negotiation order: the voice gateway `READY`
payload advertises `modes` → `initial_connection()` intersects them with
`supported_modes` and sends `SELECT_PROTOCOL` → `SESSION_DESCRIPTION` returns the
selected mode and `secret_key`. `VoiceClient.mode`, `.ssrc`, `.secret_key` are
properties backed by the connection state.

**What it does not cover.** There is no documented receive API. The usable hook is
on the connection state, not the client:

```python
state = voice_client._connection          # VoiceConnectionState
state.add_socket_listener(callback)       # callback(packet: bytes), raw UDP datagram
state.remove_socket_listener(callback)    # reading pauses when the last one goes
```

`VoiceConnectionState` owns the non-blocking UDP socket, the voice websocket,
ssrc, negotiated mode, `secret_key`, and the optional `dave_session` /
`dave_protocol_version`. `send_packet()` is the outgoing path; the listener
callbacks are the incoming path. Nothing in the library parses incoming RTP or
decodes incoming Opus for you — this project does both in
`vcbot/transcription.py:541` (`_decode`).

---

## Receive path contract (recovered, not documented upstream)

Inverse of the documented outgoing packet: `header + ciphertext(+tag) + nonce[:4]`.

```
byte 0     V/P/X/CC bits      byte 1     M/PT
bytes 2-3  sequence           bytes 4-7  timestamp
bytes 8-11 ssrc
```

`aead_xchacha20_poly1305_rtpsize`:

1. `header_size = 12 + 4 * (packet[0] & 0x0F)`.
2. If `packet[0] & 0x10` (extension bit): a 4-byte preamble sits at
   `header_size`; the extension **length** is the big-endian u16 at
   `header_size + 2`, in 4-byte words, and `header_size += 4`. The extension
   *values* are inside the ciphertext, not the header.
3. `nonce = packet[-4:] + bytes(20)` — a 4-byte counter plus 20 zero bytes, i.e.
   the 24-byte nonce XChaCha20-Poly1305 requires.
4. `payload = Aead(secret_key).decrypt(packet[header_size:-4],
   aad=packet[:header_size], nonce=nonce)`. The header, including the extension
   preamble, is authenticated as associated data. PyNaCl 1.5.0's
   `Aead.decrypt(ciphertext, aad=b'', nonce=None, encoder=...)` does take the
   nonce — the 2-argument form in older examples is only valid at construction
   time.
5. Strip the extension bytes: `opus = payload[extension_size:]`.
6. If `packet[0] & 0x20` (padding bit): `opus = opus[:-opus[-1]]`.
7. Discard the 3-byte comfort-noise/silence frame `b"\xf8\xff\xfe"`.
8. DAVE, when `dave_protocol_version` is set: the session must exist and be
   `ready`, then `opus = session.decrypt(user_id, davey.MediaType.audio, opus)`.
9. `discord.opus.Decoder.decode(opus)` → 48 kHz stereo s16 PCM.

Sequence numbers are per-SSRC and wrap; after an idle gap longer than
`RTP_RESYNC_SECONDS` the baseline is re-taken (only once a packet authenticates).

---

## discord-native-voice (deepwiki)

**What it covers.** The Rust/PyO3 replacement client: transport, IP discovery,
encryption, RTP module, video pipeline, packaging.

**What it is good for.** Confirming the wrapper-level DAVE call shapes and the
generic `encrypt(media_type, codec, payload)` / `decrypt(user_id, media_type,
payload)` argument order.

**What it is not good for.** It does not document the MLS group lifecycle, the
gateway opcodes (25 key package, 26 prepare transition, 21 …), or the DAVE
supplement framing — asked directly, it answers "not shown in this context". For
those, use the code path below rather than the wiki.

Verified `davey` 0.1.0 surface:

```python
DaveSession.encrypt_opus(packet)
DaveSession.encrypt(media_type, codec, packet)
DaveSession.decrypt(user_id, media_type, packet)
DaveSession.set_passthrough_mode(passthrough_mode, transition_expiry=None)
DaveSession.process_proposals(operation_type, proposals, expected_user_ids=None)
DaveSession.process_commit(commit)  /  process_welcome(welcome)
DaveSession.get_serialized_key_package()  /  get_user_ids()  /  .ready
MediaType.audio|video           Codec.opus|av1|h264|h265|vp8|vp9|unknown
SessionStatus.inactive|pending|awaiting_response|active
```

---

## faster-whisper

**Constructor.**

```python
WhisperModel(model_size_or_path, device="auto", compute_type="default",
             cpu_threads=0, num_workers=1, download_root=None, local_files_only=False)
```

`cpu_threads=0` means "CTranslate2 machine-wide default", not "one thread" — every
instance loaded that way claims the whole machine, and several instances then
oversubscribe each other. `vcbot/whisper_backend.py` therefore passes
`_cpu_threads()` = `worker_count() // min(whisper_streams, workers)`.

Quantisation: `float16` / `int8_float16` on CUDA, `int8` on CPU (CPU is `float32`
by default in this project's loader only because it was never pinned — `int8` is
2.5-4× faster and uses less RAM). README benchmarks, large-v2, beam 5: fp16 1m03s,
int8 59s, int8 with `batch_size=8` 16s — batching is the large win, but a
per-speaker FIFO stream cannot use it.

**`transcribe()` defaults (1.2.1).**

| parameter | default |
| --- | --- |
| `language` | `None` (auto-detect) |
| `beam_size` | `5` |
| `word_timestamps` | `False` |
| `condition_on_previous_text` | `True` |
| `vad_filter` | `False` |
| `initial_prompt` | `None` |
| `without_timestamps` | `False` |

`segments` is a **generator**: transcription happens on iteration, so a caller
that only keeps the generator does no work. The streaming backend forces
`beam_size=1` in its `transcribe` override because each pass re-transcribes the
whole buffer and later passes overwrite earlier output; `word_timestamps=True` is
kept because `ts_words` / `HypothesisBuffer` need word-level hypotheses.

`vad_filter=True` uses Silero VAD and by default only removes silences longer than
2 s; tune with `vad_parameters=dict(min_silence_duration_ms=500)`.

---

## whisper_streaming (deepwiki)

**Core.**
`OnlineASRProcessor.process_iter()` returns `(begin_time, end_time, text)` for
**newly committed** words, or `(None, None, "")`. Each call re-transcribes the
**entire retained `audio_buffer`** — so cost scales with how much audio is still
buffered, which is why buffer trimming and push rate, not the number of model
instances, set throughput.

`HypothesisBuffer` keeps continuity: `insert()` shifts ASR timestamps by
`buffer_time_offset`, drops words at or before `last_commited_time - 0.1`, and
suppresses a repeated prefix of up to five words near the previous commit
boundary. `flush()` commits the prefix that agrees with the previous hypothesis and
retains the unmatched tail for the next comparison. The progress marker is
`last_commited_time` (one `t` in the source); there is no `committed_upto`.

**Trimming.** `buffer_trimming=("segment", seconds)`: once the buffer exceeds the
threshold, cut at a completed Whisper segment inside committed audio.
`("sentence", seconds)`: cut at the second-last completed sentence, falling back to
the segment rule past 30 s. `chunk_at()` drops committed hypothesis entries,
slices the audio buffer at the sample boundary, and advances
`buffer_time_offset`. Default here is `("segment", 15)`.

**Prompt.** `init_prompt` is up to 200 characters of the most recent committed
text that has already scrolled out of the buffer. Committed text still inside the
buffer is returned separately for logging and is not prompted.

**`finish()` does not transcribe.** Verified at
`vcbot/vendor/whisper_streaming/whisper_online.py:682`: it flushes the uncommitted
hypothesis (`transcript_buffer.complete()`), clears the buffer, and returns the
same tuple shape as `process_iter()`. Ending an utterance is therefore cheap — the
expensive part is the periodic `process_iter()` pass over the whole buffer.

---

## Local sources of truth

| what | where |
| --- | --- |
| receive/decode path, RTP layout | `vcbot/transcription.py:541-604` |
| listener registration, keepalive | `vcbot/transcription.py:532`, `:617` |
| DAVE session usage | `vcbot/transcription.py:582-586` |
| model loading, thread budget, streaming override | `vcbot/whisper_backend.py` |
| vendored streaming ASR | `vcbot/vendor/whisper_streaming/whisper_online.py` |
| upstream package signatures | `.venv/bin/python -c "import inspect, davey; ..."` |
