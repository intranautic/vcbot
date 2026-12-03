# Voice bot roadmap

## 0. Priority order

- **P0 correctness:** TUI level meters, retranscription capture timeline, orphaned variants, mention safety, jitter resync accounting, `captured_at is None` crash, malformed export metadata.
- **P1 throughput and control:** buffer-proportional Whisper pushes, transcript I/O off the dispatch path, incremental level peaks, background retranscription, seekable/leased retranscription, completion caches.
- **P2 dashboard and workflow:** queue panel, marker management, config/settings, analytics, retention, playback polish.

## 1. Recording reliability

- [x] Stop capture when Discord moves the account to another channel, discard voice traffic between recordings, and drain recording finalization on shutdown in both modes.
- [x] Preserve pause boundaries under inference load.
- [x] Gate VAD on activity in new audio and isolate failures within ROCm batches.
- [x] Separate transcript echo from archive writes, bound queued WAV data, and rotate long WAV tracks.
- [x] Keep terminal selection separate from Discord chat routes and commit browser joins only after connecting.
- [x] Drain cancelled TUI commands before closing Discord; allow `stop` during recording preparation.
- [x] Handle ordinary RTP reordering and report missing Opus at capture startup.
- [x] Isolate voice lifecycle operations by connection and preserve terminal recording history.
- [x] Fix TUI level meters: read `voice.level_snapshot(now)` instead of `recording.level_snapshot(now)`, and test against a real `Recording`.
- [x] Fix the `chunk.captured_at is None` crash in transcript finalization; give every queued chunk a capture time or handle missing metadata explicitly.
- [x] Account for frames discarded when the jitter buffer resynchronizes after an idle gap: count them as lost and write gap markers instead of dropping them silently.
- [ ] Cancel a stale jitter timer when a gap fills, and classify packets arriving after timer release as late rather than duplicate.
- [x] Record the actual end of captured audio after finalization, and distinguish the stop request from the final write.
- [x] Classify sessions with recoverable transcription errors as `partial` and store the error count instead of marking the whole session `failed`.
- [x] Exclude `gap` markers from subtitles by default and only record gaps of eight or more packets.
- [ ] Coalesce gap markers by speaker and time window.
- [ ] Expose jitter depth, loss percentage, and a gap timeline in `>stats` and `>sessions show`.
- [ ] Replace a speaker's stale decoder and recent-audio window when a new SSRC arrives for the same user.
- [ ] Reuse `input_level` for TUI meters so int16 `-32768` cannot overflow.
- [x] Make transcript writes independent of the next Whisper dispatch; errors are already captured inside `_write_line`.

## 2. Local session archive

- [x] List active, finalizing, completed, partial, and failed recordings with `>sessions`.
- [x] Retrieve transcripts by session ID after leaving voice. Filter by channel, speaker, and date. Keep cross-channel browsing local to the terminal.
- [ ] List retranscription variants under each session and export a variant directly by tag.
- [ ] Merge variant segments chronologically across speakers instead of grouping by speaker.
- [x] Create retranscription variants transactionally: build in a temporary directory, rename on success, and mark or remove failed partial directories.
- [ ] Add retention and cleanup controls for old recordings, including partial and orphaned variants, with disk-usage reporting.
- [ ] Store session metadata: model, language, VAD setting, backend, transcription error count, and per-speaker talk time.
- [ ] Cache archive scans with one `os.scandir` and `DirEntry.stat`; build the listing parser once per process.

## 3. Offline transcription and exports

- [x] Add `>record --audio-only` for per-speaker WAVs without loading Whisper.
- [x] Allow retranscription with a different model, language, speaker, or time range.
- [x] Keep capture-relative timestamps and markers for gaps and reconnects so exports stay aligned with the call.
- [x] Export SRT, WebVTT, or JSON, and add `>mark <label>` for bookmarks.
- [x] Map retranscription timestamps to capture time through a per-speaker chunk timeline (or silence-padded WAVs), so `--from`/`--to`, variant segments, and live markers share one clock.
- [ ] Run retranscription as a background job with progress, cancellation, completion notice, and a model lease released between blocks.
- [x] Seek directly to `--from` and stop at `--to` in `iter_audio_blocks`.
- [ ] Resample continuously across block boundaries and cut blocks on speech activity.
- [ ] Trim silence inside retranscription blocks with VAD and add 1–2 s overlap with seam deduplication.
- [x] Tolerate malformed `segments.jsonl` records. Warn instead of writing an empty export for legacy, audio-only, or timestamp-free sessions.
- [x] Validate clock offsets strictly and reject impossible values such as `1:99`.
- [ ] Add Markdown and chronological plain-text exports, a no-gap-markers option, and an `--out` path.
- [ ] Support speaker rename persisted to `speakers.json`.
- [ ] Surface specific argument errors from `parse_retranscribe` instead of a single generic usage line.
- [ ] Fix `group_words` fallback so segment text joins with a separator.

## 4. Terminal dashboard

- [x] Launch a live Textual dashboard with the existing local command routing, voice and playback status, transcript output, and recording backlog.
- [x] Add per-speaker level meters and direct playback queue controls.
- [x] Complete channel paths and favorites from the prompt.
- [ ] Add a full playback queue panel with add, remove, move, selection, and keyboard controls.
- [ ] Add peak hold, RMS, VAD activity, and per-speaker exclusion to the level meters.
- [ ] Prefetch completion data for unvisited directories and DMs, complete recent channel IDs for `:use`, and complete arguments for `record`, `queue`, `sessions`, `export`, and `retranscribe`.
- [ ] Render only changed status sections and show background job progress in the dashboard.
- [ ] Add a per-speaker transcript pane with colors, scrollback search, and a latency/backlog sparkline.
- [ ] Add `>levels --watch` for the plain terminal.

## 5. Command safety and error handling

- [x] Prevent user-provided labels and names from creating unintended mentions in command replies.
- [x] Convert unexpected backend and model-loading exceptions into actionable command replies while keeping diagnostics in the log.
- [x] Validate the archive, speaker, and time range before loading a model for retranscription.
- [ ] Keep the terminal and TUI responsive during long retranscription instead of awaiting the whole job.
- [ ] Add `vcbot doctor` to check libopus, ffmpeg, eSpeak, CUDA/ROCm libraries, model cache, recordings-dir writability, and the Transformers pipeline import without a token.
- [ ] Add a CI smoke test for the HF/Transformers pipeline path and a Windows CUDA installer mirroring the ROCm installer.

## 6. Performance and optimizations

- [x] **P0:** Keep `segments.jsonl`, `markers.jsonl`, and `timeline.jsonl` handles open and flush per line; avoid one file open/close per transcript segment.
- [ ] **P0:** Open WAV writers with a large buffer and write in aligned blocks to reduce syscalls.
- [x] **P0:** Stop gating the next Whisper dispatch on transcript file I/O; let the single FIFO writer drain while inference proceeds.
- [ ] **P0:** Release the Whisper lease between retranscription blocks and evict a one-off model after the run so live recording is not starved.
- [ ] **P1:** Push Whisper in proportion to the retained buffer (for example 2, 4, 8 s, then the pause flush) instead of a fixed 2 s cadence; expose `--whisper-buffer-seconds` and `--whisper-push-ratio`.
- [ ] **P1:** Track level peaks incrementally instead of retaining 5 s of PCM per speaker; keep only a short PCM ring for `>levels` VAD.
- [ ] **P1:** Avoid copying PCM for the archive when the chunk is not queued; transfer ownership to the writer and snapshot only when inference also needs the buffer.
- [ ] **P1:** Cache completion data: favorites with mtime checks, command names once per bot, and prefetched nested directory entries; avoid a disk read per keystroke.
- [ ] **P1:** Bound or weakly reference `_voice_locks` so long-running processes do not retain every guild and channel key.
- [ ] **P1:** Pre-warm the configured model after connect and evict idle models after a configurable timeout; expose `--preload-model` and `--whisper-idle-seconds`.
- [ ] **P1:** Drop unused `librosa` and `soundfile` dependencies (about 225 MB of site-packages); keep `scipy` unless install size matters more than the anti-alias filter.
- [ ] **P2:** Prototype one CUDA model instance with `num_workers` instead of N full copies; gate on measured VRAM and throughput.
- [ ] **P2:** Diff TUI status strings before updating widgets; compute latency percentiles incrementally instead of sorting every second.
- [ ] **P2:** Add streaming resampling state across blocks to avoid boundary artifacts and repeated filter warm-up.
- [ ] **P2:** Offload Opus decrypt/decode for large calls only if 15+ speaker calls are a target; keep jitter ordering on the loop.
- [ ] **P2:** Lazy-import optional backends and CLI extras to reduce startup time.

## 7. Features

- [ ] Pre-roll capture during model load: start WAV capture immediately, park inference behind `model_ready`, and keep `--audio-only` unchanged.
- [ ] Config file plus runtime `>set` / `>settings` with CLI > env > file > default precedence and atomic writes.
- [ ] Background job manager for retranscription and export with progress, cancel, and history.
- [ ] Transcription quality knobs and vocabulary prompt (`>record --prompt`, hallucination/no-speech thresholds).
- [ ] Translation mode (`>record --translate en`) using the existing translate task and ROCm `generate_kwargs`.
- [ ] Keyword alerts (`>watch add <term>`) with automatic markers, TUI highlight, and optional bell.
- [ ] Marker management: `>mark <session> <time> <label>`, `>markers list`, and `>markers remove`.
- [ ] Speaker rename and optional diarization for recordings with unknown speakers.
- [ ] Transcript search across sessions with context lines.
- [ ] Per-speaker talk-time analytics and a session summary.
- [ ] Auto-record rules triggered by joining a channel, user presence, or keywords; `>record --until` and `>record pause|resume`.
- [ ] Opt-in Discord transcript mirror to a configured channel.
- [ ] Playback queue enhancements: shuffle, repeat, volume, seek, `>nowplaying`, playlist import, and gapless prefetch.
- [ ] Clip export: `>clip <session> <from> <to>` producing a WAV or Opus file.
- [ ] TTS voice preview, SSML support, and per-guild voice defaults.
- [ ] Retention policies and automatic cleanup.
- [ ] Live caption overlay or a compact always-on-top transcript window.
- [ ] Persistent prompt history, fuzzy completion, and completion metadata from command short docs.

## 8. Test coverage

- [ ] Add regression tests for the TUI meter source, `captured_at is None`, resync accounting, timer cancellation, late-packet classification, finalization markers, partial-error status, gap threshold, and SSRC replacement.
- [ ] Add export tests for malformed JSON, empty/legacy sessions, variant tags, chronological merge, and failure cleanup.
- [ ] Add retranscription tests for capture-time mapping, background progress/cancel, lease release, seek/early exit, VAD trimming, seam overlap, and strict offsets.
- [ ] Add completion tests for cache misses, DMs, recent IDs, and new command arguments.
- [ ] Add performance smoke tests for JSONL/WAV write throughput, dispatch independence, and retranscription seek I/O.
- [ ] Add a CI smoke test for the Transformers pipeline path on CPU with a tiny model.

## Suggested sequencing

1. **Quick wins:** TUI meter fix, `captured_at` crash, transcript I/O off dispatch, persistent JSONL handles, dead dependencies, completion history/cache, pre-roll capture, `--preload-model`.
2. **Inference throughput:** buffer-proportional pushes, then leased/seekable retranscription, then CUDA `num_workers` behind a measurement gate.
3. **Console UX:** background jobs, dashboard queue/transcript panes after incremental levels, config/settings, auto-record.
4. **Accuracy and breadth:** quality prompts, translation, keyword alerts, session management, playback polish, doctor/packaging.
5. **Conditional:** Opus decode offload for 15+ speaker calls, archive scan tuning.
