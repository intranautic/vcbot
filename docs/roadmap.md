# Voice bot roadmap

## 1. Recording reliability

- [x] Stop capture when Discord moves the account to another channel, discard voice traffic between recordings, and drain recording finalization on shutdown in both modes.
- [x] Preserve pause boundaries under inference load.
- [x] Gate VAD on activity in new audio and isolate failures within ROCm batches.
- [x] Separate transcript echo from archive writes, bound queued WAV data, and rotate long WAV tracks.
- [x] Keep terminal selection separate from Discord chat routes and commit browser joins only after connecting.
- [x] Drain cancelled TUI commands before closing Discord; allow `stop` during recording preparation.
- [x] Handle ordinary RTP reordering and report missing Opus at capture startup.
- [x] Isolate voice lifecycle operations by connection and preserve terminal recording history.

## 2. Local session archive

- [x] List active, finalizing, completed, partial, and failed recordings with `>sessions`.
- [x] Retrieve transcripts by session ID after leaving voice. Filter by channel, speaker, and date. Keep cross-channel browsing local to the terminal.

## 3. Offline transcription and exports

- [x] Add `>record --audio-only` for per-speaker WAVs without loading Whisper.
- [x] Allow retranscription with a different model, language, speaker, or time range.
- [x] Keep capture-relative timestamps and markers for gaps and reconnects so exports stay aligned with the call.
- [x] Export SRT, WebVTT, or JSON, and add `>mark <label>` for bookmarks.

## 4. Terminal dashboard

- [x] Launch a live Textual dashboard with the existing local command routing, voice and playback status, transcript output, and recording backlog.
- [x] Add per-speaker level meters and direct playback queue controls.
- [x] Complete channel paths and favorites from the prompt.
