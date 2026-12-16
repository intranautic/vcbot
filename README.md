# Discord voice selfbot

Play local audio, YouTube, or SoundCloud in a voice call, speak text with
eSpeak, and record and transcribe other participants locally with WhisperStreaming.

## Setup

Use Python 3.11 or newer. Install FFmpeg for
link playback and other audio formats, eSpeak NG (or eSpeak) for `>tts`, and
the Opus shared library for voice. On Debian or Ubuntu:

```sh
sudo apt install ffmpeg espeak-ng libopus0 python3-venv
```

From a checkout, install into the Python environment you already use:

```sh
python -m pip install .
vcbot
```

You can also install a release wheel with `python -m pip install path/to/vcbot-<version>-py3-none-any.whl`.
Use a virtual environment if your system Python is externally managed. Once
installed, `vcbot` and `python -m vcbot` run from any directory.

CPU transcription needs no CUDA libraries. For NVIDIA GPU transcription,
install CUDA 12 cuBLAS and cuDNN 9. The bot loads them from the system or
from NVIDIA's wheels installed in the same Python environment:

```sh
python -m pip install ".[cuda]"
```

On Windows, run the same command in your Python environment or make the CUDA
and cuDNN DLLs available on `PATH`.

### AMD GPU (ROCm, Linux x86-64)

The installer checks the active Python and then `/usr/bin/python3` for ROCm
PyTorch 2.6 or newer. It checks FP16 execution when a GPU is visible. From a
checkout, run:

```sh
sh packaging/install-rocm.sh --editable
```

If ROCm PyTorch is in an externally managed distro Python, use a reusable
environment that can see its packages. `--python` also lets you select
another interpreter explicitly:

```sh
sh packaging/install-rocm.sh --editable --python /usr/bin/python3 --venv .venv-rocm
```

If no compatible Torch is found, add `--install-torch` to explicitly allow a
wheel download. Set `ROCM_INDEX_URL` to choose a
[PyTorch ROCm wheel index](https://pytorch.org/get-started/locally/) other than
the default ROCm 7.2 index. For a manual install using a Python that already
has compatible ROCm PyTorch, run `python -m pip install ".[rocm]"`.

Use the launch command printed by the installer so the bot runs with the same
interpreter as ROCm PyTorch.

Run `>gpu` in Discord to check whether the installed CUDA and ROCm backends
can use a GPU. This check does not download models or require a voice connection.

ROCm Whisper uses `$XDG_CONFIG_HOME/miopen` for MIOpen's per-user tuning data
when `XDG_CONFIG_HOME` is an absolute path, or `~/.config/miopen` otherwise.
Set `MIOPEN_USER_DB_PATH` before launching the bot to use a different directory.
`MIOPEN_LOG_LEVEL` defaults to `3` (errors only) so MIOpen does not warn when an
installed `.HIP.fdb.txt` under `/opt/rocm` is absent for your GPU.

On Linux x86-64, you can also extract the `vcbot-<version>-rocm-linux-x86_64.zip`
from a GitHub release and run `sh install-rocm.sh` in the extracted directory.
The release installer accepts the same options except `--editable`.

## Running the bot

Set `DISCORD_USER_TOKEN` in the environment and run `vcbot`.
Keep the token out of source files and shell history. This program signs in
as a user account; Discord prohibits selfbots on its platform.

## Startup options

Run `vcbot --help` to see every option. Flags override environment
variables, which override built-in defaults. Leave the token in
`DISCORD_USER_TOKEN` when possible; a token passed as `--discord-user-token`
(`--token`) can appear in shell history and in the process list.

```sh
vcbot --whisper-backend cpu --whisper-model base --whisper-streams 1
vcbot --prefix '!' --reply-delete-after 30 --recordings-dir ./voice-logs --debug
```

| Flag | Environment variable | Default |
| --- | --- | --- |
| `--discord-user-token` | `DISCORD_USER_TOKEN` | Required |
| `--interactive` | — | Off; open a local command prompt alongside the connected bot |
| `--tui` | — | Off; open the live Textual dashboard and command console |
| `--prefix` | `SELFBOT_PREFIX` | `>` |
| `--reply-delete-after` | `SELFBOT_REPLY_DELETE_AFTER` | 20 seconds |
| `--voice-timeout` | `SELFBOT_VOICE_TIMEOUT` | 20 seconds |
| `--tts-voice` | `SELFBOT_TTS_VOICE` | `en-us+whisper` |
| `--tts-speed`, `--tts-pitch`, `--tts-amplitude` | `SELFBOT_TTS_SPEED`, `SELFBOT_TTS_PITCH`, `SELFBOT_TTS_AMPLITUDE` | eSpeak defaults; each `>tts` call can override them |
| `--recordings-dir` | `SELFBOT_RECORDINGS_DIR` | `./recordings` |
| `--whisper-model` | `WHISPER_MODEL` | `turbo` |
| `--whisper-language` (`--whisper-lang`) | `WHISPER_LANGUAGE` | `en`; `auto` detects the language on every chunk |
| `--whisper-vad` / `--no-whisper-vad` | `WHISPER_VAD=1` | Off; runs Silero VAD on each chunk to drop non-speech |
| `--whisper-backend` (`--whisper-device`) | `WHISPER_BACKEND` | `auto` (CUDA, then ROCm, then CPU); also accepts `cpu`, `cuda`, and `rocm` |
| `--whisper-streams` | `WHISPER_STREAMS` | 2 on CPU, 4 on CUDA, or 1 on ROCm |
| `--whisper-workers` | `WHISPER_WORKERS` | Available logical CPUs, capped at 32 by default |
| `--whisper-vram-percent` | `WHISPER_VRAM_PERCENT` | 75% on CUDA and ROCm |
| `--whisper-buffer-seconds` | `WHISPER_BUFFER_SECONDS` | 2 seconds; initial audio retained before a push |
| `--whisper-push-ratio` | `WHISPER_PUSH_RATIO` | 2; multiplies the next target while the previous push is still busy |
| `--whisper-chunk-seconds` | `WHISPER_CHUNK_SECONDS` | Legacy base buffer (1–10); `--whisper-buffer-seconds` takes precedence |
| `--whisper-pause-seconds` | `WHISPER_PAUSE_SECONDS` | 1 second |
| `--preload-model` / `--no-preload-model` | `WHISPER_PRELOAD_MODEL=1` | Off; load the configured model when the gateway becomes ready |
| `--whisper-idle-seconds` | `WHISPER_IDLE_SECONDS` | Never; evict pooled models after this much idle time |
| `--debug` / `--no-debug` | `SELFBOT_DEBUG=1` | Off |

## Commands

Run `vcbot --tui` to open a live dashboard alongside the Discord connection.
The dashboard defaults to Catppuccin Mocha with pink accents.
It shows gateway latency, voice connection state, playback and queue status,
and recording backlog and write health. Command replies and live transcript
output appear in the local log panel. Type `help` or any bot command with or
without its prefix; `:ls`, `:cd`, and `:use` work as in the plain console.
Use **F5** to hide or show the voice explorer. Click a folder or use **Tab**
to focus the tree, **↑/↓** to navigate, and **Enter** to open or close folders.
Browse **Guilds** by server and category, or open **DMs** for individual and
group calls. Reopen a folder to refresh it. The explorer lists every cached
voice and stage channel; channels that are not currently joinable are marked
`[stage]`, `[full]`, or `[no access]`. Channels within each category are sorted
by current population, most members first. Selecting a channel fills in a `join`
command; press **Enter** in the command bar to connect.
Drag the divider beside the explorer to resize its width, or drag the divider
between the dashboard and output log to resize their heights. **Ctrl+←/→**
resizes the explorer and **Ctrl+↑/↓** resizes the dashboard from the keyboard.
The layout scales proportionally when the terminal is resized, and **F5**
remembers the explorer width while hidden.
Press Ctrl+Q or enter `:quit` to disconnect and finalize recordings.

Run `vcbot --interactive` in a terminal on Linux, macOS, or Windows to control
the bot without sending Discord messages. The bot still signs in to Discord for
voice and continues to accept chat commands. Wait for the `vcbot>` prompt, then
type `help` or any command below, with or without the configured chat prefix.
Replies and long transcripts are printed in the terminal.

Command history is saved to `~/.local/state/vcbot/command-history` (or
`$XDG_STATE_HOME/vcbot/command-history`) and shared with the TUI; use Up/Down
to recall earlier commands. Press Tab to complete commands, browse paths,
server folder names, and `discover` server names or `--sort`.

```text
vcbot> join https://discord.com/channels/<server_id>/<voice_channel_id>
vcbot> record --language en
vcbot> log 10
vcbot> stop
vcbot> leave
vcbot> :quit
```

Browse voice destinations with `:ls`, `:cd <directory>`, and `:pwd`. The root
contains `/guilds` and `/dms`. Servers contain category folders and any
uncategorized voice channels; `/dms` contains direct and group conversations.
Use names or the IDs shown by `:ls`. Use `:cd ..` to go up or `:cd /` to go back
to the root.

```text
:cd /guilds/My Server/Team Calls
:ls
>join Daily Sync
:cd /dms
:ls
>join Alice
```

Use a channel ID if several channels have the same name. You can also join
by full path, such as `>join /dms/Alice`, or skip `guilds/` at the root, such as
`>join My Server/Team Calls/Daily Sync`. While browsing a server or one of its
categories, `>discover` and `>discover --sort` default to that server.
A successful terminal `join` selects the destination for follow-up commands
like `>record`. Browsing and failed joins leave the selection unchanged.

Use `:use <channel ID or Discord channel link>` to select a channel directly.
`:where` shows the selected command channel and `:use clear` clears it.
`:quit`, Ctrl+C, or end-of-input closes the bot and saves any still-finalizing recordings.

The terminal and Discord share voice connections. If your current conversation
has no voice route and exactly one call is connected, commands such as `record`,
`stop`, and `leave` use that call, regardless of where you joined. If several
calls are connected, use the destination or the conversation that joined the call.
Voice lifecycle work is serialized per guild or private call, so a slow connect
or disconnect in one server does not block another call. Discord `>log` and
`>rolling` share this routing for live recordings, including recordings started
in the terminal. Archived transcripts in Discord follow the conversation's
voice route. Terminal `>log` keeps the last terminal recording even after `:use`
changes or leaving voice.

WAV tracks start as `<speaker_id>.wav` and continue as
`<speaker_id>.part0002.wav`, and so on, before reaching the WAV format limit.
If the shared 32 MiB WAV write backlog fills, recording continues and `>stats`
reports how much audio could not be queued for WAV. Affected sessions are marked
`partial` in the local archive unless they also encounter a recording failure.

You can also type these commands as regular Discord messages. Chat replies, including help and transcript
attachments, are visible in the conversation before being deleted after
about 20 seconds. Only the signed-in account can run commands directly;
other users can mention that account to run `@user >tts hello`, `@user >log 10`,
or `@user >rolling 15`. Public transcript commands use the current server's
voice connection or the matching private call. Without a local connection,
they look only in the current chat's recording history.

| Command | What it does |
| --- | --- |
| `>help`, `>ping` | Show command help or gateway latency. |
| `>list dms` | List direct messages and group DMs with channel IDs you can pass to `:use` in the terminal. |
| `>list servers` | List the signed-in account's servers with their server IDs. |
| `>discover [--sort] [server name or ID]` | List joinable voice channels, their occupancy, and copyable join commands. Defaults to the current server. Use `--sort` to show channels with the most connected users first. |
| `>join [voice channel or link]` or `>join <server_id> <channel_id>` | Join the current DM/group call or a server voice channel. Links and ID pairs work from outside that server. |
| `>favorite [add <alias> \| remove <alias>]` | List or manage saved server voice channels. Save the connected channel with `>favorite add standup`, then return with `>join @standup`. |
| `>vc_active` | Show which voice session this conversation controls, including connection, playback, and recording status. |
| `>vc_list` | List who is connected and whether each person is muted or deafened. Uses the current voice channel's chat, your connected channel in the server, or the active DM/group call. |
| `>diagnostics` | Check gateway and voice connectivity, local tools, and recording packet and queue counts. |
| `>gpu` | Check CUDA and ROCm acceleration for Whisper and show the configured backend. |
| `>tts [options] <text>` | Speak text in the active call. |
| `>voices [query]` | List or filter installed voices and variants. |
| `>play <url or path>` | Play a public YouTube or SoundCloud link, or an audio file on the machine running the bot. Links use yt-dlp and FFmpeg. |
| `>pause`, `>resume`, `>skip` | Control active playback. Recording continues independently. |
| `>queue [add <URL or path> \| remove <n> \| move <from> <to> \| clear]` | Show current and pending playback or edit the connection's queue. Pending positions start at 1. |
| `>models` | List the model names accepted by `>record`, including models that download on first use. |
| `>record [--language <code\|auto>] [--vad\|--no-vad] [model]` | Start recording and transcribing the active call. The language defaults to the configured `en` and skips per-chunk language detection. VAD defaults to the configured value. |
| `>record --audio-only` | Save per-speaker WAVs without loading Whisper or creating a transcript. Use this flag by itself. |
| `>record exclude <user>`, `>record include <user>`, `>record excluded` | Manage or list speaker exclusions for the active recording. Use a user mention, ID, or unambiguous name in the call. |
| `>stats` | Show recording duration, backlog, recent p95 latency by stage, time to first text, skipped transcription, and write status. |
| `>levels` | Show each speaker's last packet and peak decoded level over five seconds while recording. Reports speech detection when VAD is on. |
| `>vad` | Toggle Silero VAD on or off. Applies to the active recording immediately and becomes the default for later recordings. |
| `>log <n>` | Show the last `n` lines of the current or latest transcript. Long results are sent as an attachment. |
| `>rolling [size]` | Discord chat only. Post the latest transcript lines (default: 15) and edit that message as the current recording produces text. The message keeps the newest lines that fit and remains in chat after recording ends. Run it again to start updating a new message. |
| `>sessions [list]` or `>sessions show <session ID> [lines]` | Browse saved recordings and read transcripts in the local terminal, even after leaving voice. |
| `>mark <label>` | Add a bookmark to the active recording's capture-relative timeline. |
| `>export [session ID] [srt\|vtt\|json]` | Export a saved transcript with timestamps and markers. Defaults to SRT and the active or latest session. |
| `>retranscribe [session ID] [--model M] [--language L] [--speaker ID] [--from TIME] [--to TIME]` | Re-run Whisper over archived speaker WAVs, optionally for one speaker or time range, into a timestamped variant. |
| `>stop` | Finish writing the recording and transcript without leaving voice. |
| `>leave` | Disconnect immediately. Any active recording keeps finalizing its transcript in the background; use `>stop` first if you want to wait for it. |

In the terminal, `sessions list --channel <ID> --speaker <ID> --since 2026-12-01`
filters by voice channel, WAV track owner, and inclusive UTC start date. The
list defaults to 20 results (`--limit` accepts up to 100). Copy a session ID
into `sessions show <ID>` to read its last 50 transcript lines. Older
recordings without a status file appear as `archived`; recordings left open
after a process exit appear as `interrupted`. `>sessions show` also lists the
latest gap, reconnect, exclusion, and bookmark entries from the session
timeline.

Timestamped transcript segments are stored in `segments.jsonl` beside each
recording, and timeline events in `markers.jsonl`. Exports combine both:
`>export srt`, `>export vtt`, and `>export json` write `transcript.srt`,
`transcript.vtt`, or `transcript.json` in the session directory. Discord replies
attach the file only in the channel where the recording was made.
Retranscription writes each run to
`retranscriptions/<timestamp>-<model>-<language>-<range>/` with its own
transcript, segments, markers, speaker names, and request settings, leaving the
original recording untouched. Times accept seconds, `MM:SS`, or `HH:MM:SS`.

The local prompt completes command names, `:cd`/`:ls` paths, channel names,
and saved `@favorite` aliases. Browse with `:ls`, `:cd`, and `:pwd`; press Tab
to complete. The live Textual dashboard shows per-speaker level meters and
binds F2 to pause/resume, F3 to skip, and F4 to clear the pending queue.
Scroll the output with the mouse wheel and drag to select log text, then
click **Copy** or press **Ctrl+C**. New output follows the bottom of the
log unless you scroll up or select text. Click the command field to resume typing.
In the command field, press **↑** and **↓** to browse commands from this and
previous sessions. Press **↓** past the newest entry to restore your draft.
**Ctrl+Backspace** (or **Ctrl+W**) deletes the word to the left of the cursor.

In a server, try `>join General Voice` or pass a channel mention or ID. With
no argument, `>join` uses the voice channel whose chat you are typing in
or the channel the signed-in account is currently in. To join from another
server or a private conversation, send `>join <server_id> <channel_id>` or
`>join https://discord.com/channels/<server_id>/<channel_id>`. The signed-in
account needs access to that channel. After a remote join, you can run voice
commands in the conversation that started the join or in the destination
server. Replies (including `>vc_list` and `>log`) appear where you run the
command. Run `>join` for a local channel or call to switch that conversation
back to local controls.

Favorites are saved per account in the recordings directory and survive channel
renames. The playback queue starts automatically when the call is idle and
advances after playback ends or you use `>skip`. `>queue clear` removes pending
items; current playback or an item already preparing continues.

Excluding a speaker blocks new audio from both WAV capture and transcription
until they are included again or you start a new recording. Audio captured
before exclusion still saves and finishes transcribing. `>stats` reports WAV
writes separately from audio skipped under transcription load.

TTS options go before the text: `--voice` (`-v`, default `en-us+whisper`),
`--speed` (`-s`, 80–450 words per minute), `--pitch` (`-p`, 0–99), and
`--amplitude` (`-a`, 0–200). Example: `>tts --voice fr --speed 140 Bonjour`.
Loud playback and TTS leave 6 dB of peak headroom before Opus encoding.
Recording also leaves 6 dB of headroom inside the Opus decoder before saving
16-bit WAV files.

## Troubleshooting

- Run `>ping` to verify commands are reaching the bot. Run `>vc_active` to see
  where voice commands will go. If Discord shows you in voice but the bot has
  no connection, run `>join` to establish its audio session.
- Run `>diagnostics` while recording to see whether voice packets arrive and
  decode. The decoded count excludes Discord's silence packets; reordered,
  lost, and duplicate RTP frames are counted separately. A low count while
  nobody is speaking is normal. `>record` checks for libopus up front and
  reports a missing library instead of starting a silent recording.
- Start with `vcbot --debug` for command, voice, playback,
  and recording logs in the terminal.

## Recording

WhisperStreaming runs a separate online processor for each speaker. During
continuous speech it receives the retained audio after about two seconds by
default, confirms words that agree across successive passes, and trims
completed segments to keep the working audio window short. If a speaker's
previous push is still queued or transcribing, the next target grows by
`--whisper-push-ratio` (2, 4, then 8 seconds by default) instead of adding more
small chunks. Once that target is reached and the stream is free, all retained
audio is pushed. A pause, speaker disconnect, or recording stop flushes any
remaining words. WhisperStreaming uses faster-whisper with CTranslate2 on CPU
and NVIDIA CUDA, and Transformers with PyTorch on AMD ROCm.
On ROCm, one model can batch up to four ready speakers from the same call
when their language and decoder prompt match. Each speaker's audio still runs
in order; lone speakers are processed as soon as their audio is ready. If a
batch fails, smaller retries let unaffected speakers continue. When multiple
Whisper streams and workers are configured, independent batches from the same
call can run concurrently, subject to the shared model pool's memory budget.
If `auto` detects a CUDA setup error and ROCm is unavailable, it reports the CUDA
error. Use `--whisper-backend cpu` to select CPU explicitly.

Use `>record base` for a lighter model, especially on CPU. Model selection
follows the command argument, then the configured default (`turbo`). The
first use of a model may download weights from Hugging Face. `>models` lists
the names for the selected backend:

| Family | Model names |
| --- | --- |
| Tiny through medium | `tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en` |
| Large | `large-v1`, `large-v2`, `large-v3` (alias `large`), `large-v3-turbo` (alias `turbo`) |
| Distil-Whisper | `distil-small.en`, `distil-medium.en`, `distil-large-v2`, `distil-large-v3`, `distil-large-v3.5` |

All three backends support these names. CPU and CUDA use faster-whisper's
CTranslate2 weights; ROCm loads the corresponding PyTorch checkpoints.
Distil-Whisper checkpoints are trained for English speech.

`WHISPER_STREAMS` caps the total number of loaded or loading
Whisper instances across all calls and model names in the process. The default
is 2 on CPU, 4 on CUDA, or 1 on ROCm. Set the limit to 1 if RAM or VRAM is
limited. Idle instances are reused or evicted if another model needs their slot.
Set `--preload-model` to load the configured model as soon as the gateway is
ready, and `--whisper-idle-seconds` to release pooled models that have been
unused for that long. Idle eviction never interrupts a checked-out model.

Whisper detects the spoken language separately on every chunk unless one is
given. Set `--whisper-language es` (or `WHISPER_LANGUAGE`) to make that the
default for every recording, or pass `>record --language es` to override it
for one session. Use `auto` to keep detecting. Fixing the language removes
the detection pass from each inference, and `>vc_active` and
`>diagnostics` show the language in use. English-only models (`base.en` and
similar) only accept `en` (or `auto`, which still transcribes as English).

Voice activity detection is off by default. Set `--whisper-vad` (or
`WHISPER_VAD=1`) to run Silero on each speaker's new audio. Chunks without
detected speech skip Whisper. When speech resumes, Whisper gets up to 200 ms
of preceding context, and the WAV keeps all captured audio. Pass
`>record --vad` or `>record --no-vad` to override it for one
session. VAD state appears in `>vc_active` and `>diagnostics`. Use `>stats`
to compare the buffering, queue, VAD, model wait and inference times.

The transcription worker pool is sized separately, using the logical CPUs
available to the process (at least 1 and at most 32). On CUDA and ROCm, model
admission also targets 75% of total GPU memory by default. Set
`WHISPER_VRAM_PERCENT` to a whole number from 1 to 100 to change that target.
The check accounts for other GPU usage and reserves an estimated inference
footprint for each Whisper instance, including loads in progress. The
effective instance limit can therefore be lower than `WHISPER_STREAMS`.
The budget is an estimate: inference peaks and memory changes in other
processes can still cause higher usage. It does not apply to CPU recording.

Sessions write `<user_id>.wav` tracks under the recordings directory.
Sessions with Whisper enabled also write `<session>/transcript.txt`. The WAVs contain captured
speech chunks at 48 kHz stereo; they omit gaps with no received audio.
Silence, near-silence, and brief spikes are skipped before Whisper
inference; captured audio is still saved to the WAV tracks. Processed
lines appear in the terminal as well as the transcript. Each call can queue
up to 32 audio chunks or 60 seconds of audio, whichever fills first. Under
sustained load, the recorder continues saving WAVs and skips new transcription
work when the queue is full. `>diagnostics` shows the skipped audio duration.
`>stop` waits for queued transcription to finish. Record only with
participants' knowledge and permission.

## Packaging

The project is a PEP 517 package built with hatchling, so `pip install .` and
`uv build` both work. `vcbot` is a console script (`vcbot = "vcbot.cli:main"`)
and `python -m vcbot` runs the same entry point; the version lives in
`vcbot/__init__.py`.

```sh
python -m pip install -e ".[dev]"
python -m unittest discover -s tests
python -m ruff check vcbot tests packaging
python -m build
python packaging/bundle_rocm.py dist/*.whl
```

`python -m build` produces a source archive and a universal wheel. The optional
ROCm bundle adds the installer to that same wheel; neither step installs GPU
dependencies or probes a device.

The offline `unittest` suite covers
configuration and CLI startup, Discord commands and voice receive, speech and
media playback, recording, and Whisper inference and model pooling. It does not
require a Discord token, remote media, external audio tools, or a GPU.

### Continuous integration

`.github/workflows/ci.yml` runs on every push to `master` and on pull requests:

- **lint** — ruff over `vcbot/`, `tests/`, and `packaging/`.
- **test** — the unit tests, the console script and `python -m vcbot` on Python
  3.11, 3.12 and 3.13.
- **package** — builds the sdist, wheel and ROCm installer bundle. It installs
  the sdist and wheel into throwaway environments, runs the entry points from
  outside the checkout, and checks the wheel layout and ROCm bundle.

Pushing a `v*` tag runs `.github/workflows/release.yml`, which refuses to
publish unless the tag matches `vcbot/__init__.py`, then attaches the built
artefacts to a GitHub release.

## Code layout

Everything below lives in the `vcbot/` package.

- `cli.py` parses the command line and then imports the application, so
  `--help` and argument errors never load Discord or Whisper.
- `config.py` defines startup options, environment fallbacks, and defaults.
- `main.py` registers commands, handles voice connections and playback
  reservations, and sets the reply deletion timer.
- `terminal.py` runs the local prompt and routes commands through the same handlers.
- `speech.py` prepares audio from eSpeak, local files, or yt-dlp links.
- `transcription.py` receives Discord voice packets, segments audio, and
  writes WAVs and transcripts using bounded Whisper concurrency. While
  recording, it keeps the voice UDP socket active through quiet periods.
- `whisper_backend.py` connects WhisperStreaming processors to the shared
  model pool and checks CUDA and ROCm VRAM.
- `vendor/whisper_streaming/` contains the online WhisperStreaming module and license
  derived from [WhisperStreaming revision `6da90b4`](https://github.com/ufal/whisper_streaming/tree/6da90b44b7e50d79695e68166d2a2c7609c75abb).
