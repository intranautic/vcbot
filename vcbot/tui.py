"""Live Textual dashboard for the connected selfbot."""

import asyncio
import io
import logging
import sys
from dataclasses import replace

from textual import events
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.theme import BUILTIN_THEMES
from textual.widgets import Footer, Input, RichLog, Static

from .terminal import NO_CHANNEL, Terminal, clean_output
from .transcription import input_level


class TerminalLogHandler(logging.Handler):
    """Use the current stderr so Textual can capture background logs."""

    def emit(self, record):
        try:
            print(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def _unsupported_fileno():
    raise io.UnsupportedOperation("fileno")


class OutputLog(RichLog):
    def __init__(self):
        super().__init__(id="output", max_lines=1000, wrap=True)
        self.pending = {False: "", True: ""}

    def on_mount(self):
        self.begin_capture_print()
        for stream in (sys.stdout, sys.stderr):
            try:
                fd = stream.fileno()
            except Exception:
                continue
            if fd < 0:
                stream.fileno = _unsupported_fileno

    def on_print(self, event: events.Print):
        lines = (self.pending[event.stderr] + event.text).split("\n")
        self.pending[event.stderr] = lines.pop()[-4096:]
        if lines:
            self.write(clean_output("\n".join(lines)))


class LiveConsole(App):
    TITLE = "vcbot · Live console"
    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("f2", "toggle_pause", "Pause/Resume"),
        ("f3", "skip_track", "Skip"),
        ("f4", "clear_queue", "Clear queue"),
    ]
    CSS = """
    #gateway, #context { height: auto; padding: 0 1; }
    #dashboard { height: auto; max-height: 45%; border: round $primary; padding: 0 1; }
    #dashboard Static { height: auto; }
    #output { height: 1fr; border: round $primary; }
    Input { dock: bottom; }
    """

    def __init__(self, bot, prefix):
        super().__init__()
        mocha = BUILTIN_THEMES["catppuccin-mocha"]
        theme = replace(mocha, name="catppuccin-mocha-pink", accent=mocha.primary)
        self.register_theme(theme)
        self.theme = theme.name
        self.bot = bot
        self.commands = Terminal(bot, prefix, reply=self.write_reply)
        self.command_task = None
        self.stop_task = None
        self.command_name = None
        self.closing = False
        self.drain_task = None

    async def run_live(self):
        try:
            await self.run_async()
        finally:
            await self.drain_commands()

    async def drain_commands(self):
        if self.drain_task is None:
            self.closing = True
            self.drain_task = asyncio.create_task(self._cancel_commands())
        await asyncio.shield(self.drain_task)

    async def _cancel_commands(self):
        tasks = [task for task in (self.command_task, self.stop_task) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def action_quit(self):
        if not self.closing:
            self.write_reply("Shutting down…")
            await self.drain_commands()
            self.exit()

    def compose(self) -> ComposeResult:
        yield Static("Discord: Connecting…", id="gateway", markup=False)
        yield Static(id="context", markup=False)
        with VerticalScroll(id="dashboard") as dashboard:
            dashboard.border_title = "Voice and recording"
            yield Static(id="voice", markup=False)
            yield Static(id="levels", markup=False)
        output = OutputLog()
        output.border_title = "Command replies and live output"
        yield output
        yield Input(placeholder="help, :ls, :use <channel>, F2 pause, F3 skip, F4 clear queue", id="command")
        yield Footer()

    async def on_mount(self):
        self.query_one(Input).focus()
        self.write_reply("Use :ls / :cd to browse, :use to select a command channel, and :quit to exit.")
        await self.refresh_status()
        self.set_interval(1, self.refresh_status)

    def write_reply(self, text):
        self.query_one(OutputLog).write(clean_output(text))

    async def on_input_submitted(self, event: Input.Submitted):
        line = event.value.strip()
        if await self.submit_line(line):
            event.input.clear()

    async def submit_line(self, line):
        if self.closing or not line:
            return False
        if line == ":quit":
            await self.action_quit()
            return True
        name = line.split(maxsplit=1)[0].removeprefix(self.commands.prefix)
        if any(task is not None and not task.done() for task in (self.command_task, self.stop_task)):
            if name == "stop" and self.command_name == "record" and (self.stop_task is None or self.stop_task.done()):
                self.stop_task = asyncio.create_task(self.run_command(line))
            else:
                self.write_reply("A command is still running. Press Enter again when it finishes.")
                return False
        else:
            self.command_name = name
            self.command_task = asyncio.create_task(self.run_command(line))
        self.write_reply(f"> {line}")
        return True

    async def action_toggle_pause(self):
        await self.run_voice_control("pause", paused_line="resume")

    async def action_skip_track(self):
        await self.run_voice_control("skip")

    async def action_clear_queue(self):
        await self.run_voice_control("queue clear")

    async def run_voice_control(self, line, *, paused_line=None):
        from .main import voice_in_context

        voice = voice_in_context(await self.commands.command_context())
        if voice is None:
            self.write_reply("No active voice session selected.")
            return
        if paused_line is not None and voice.is_paused():
            line = paused_line
        await self.submit_line(line)

    async def run_command(self, line):
        try:
            await self.commands.execute(line)
            if not self.closing:
                await self.refresh_status()
        except Exception:
            logging.getLogger(__name__).exception("Console command failed")

    async def refresh_status(self):
        from .main import latency_text, playback_labels, playback_queues, preparing_playback, voice_in_context

        gateway = "Connecting or reconnecting"
        voice = None
        if self.bot.is_ready():
            gateway = f"Ready · {latency_text(self.bot.latency)}"
            voice = voice_in_context(await self.commands.command_context())
        clients = self.bot.voice_clients
        connected = sum(client.is_connected() for client in clients)
        self.query_one("#gateway", Static).update(f"Discord: {gateway} · Voice connections: {connected}/{len(clients)}")
        channel = self.commands.channel
        target = "none" if channel is NO_CHANNEL else f"{channel} ({channel.id})"
        context = f"Browse: {self.commands.tree.path} · Command channel: {target}"
        self.query_one("#context", Static).update(clean_output(context))

        if voice is None:
            lines = ["Select a voice session with :use." if connected > 1 else "No active voice session selected."]
            level_lines = ["Levels: no active voice session"]
        else:
            destination = str(voice.channel)
            if voice.guild:
                destination = f"{voice.guild.name} / {destination}"
            lines = [f"{destination} · {'Connected' if voice.is_connected() else 'Disconnected'}"]
            level_lines = ["Levels: idle"]
            if voice in preparing_playback:
                playback = "Preparing"
            elif voice.is_paused():
                playback = "Paused"
            elif voice.is_playing():
                playback = "Playing"
            else:
                playback = "Idle"
            title = playback_labels.get(voice, (None, None))[1]
            queue = playback_queues.get(voice)
            queued = len(queue.pending) if queue else 0
            lines.append(f"Playback: {playback}{f' · {title}' if title else ''} · {queued} queued")
            recording = voice.recording
            if recording is not None:
                if not recording.audio_only:
                    lines.append(f"Whisper: {recording.model_name} · {recording.streams.device} · {recording.language}")
                lines.append(f"Speaker streams tracked: {len(voice.speakers)}")
                health = recording.health(voice.speakers.values(), asyncio.get_running_loop().time())
                lines.extend(line.replace("**", "").replace("`", "") for line in health)
                try:
                    packets_by_user = voice.level_snapshot(asyncio.get_running_loop().time())
                except (AttributeError, TypeError):
                    packets_by_user = {}
                if isinstance(packets_by_user, dict) and packets_by_user:
                    level_lines = ["Levels:"]
                    for user_id, packets in sorted(packets_by_user.items()):
                        try:
                            pcm = b"".join(packet[1] for packet in packets)
                            if len(pcm) < 2:
                                continue
                            level = input_level([pcm], None)[0]
                        except (TypeError, ValueError):
                            continue
                        bar = "█" * max(1, round(level * 20)) if level else "·"
                        try:
                            name = recording._speaker_name(voice.channel, user_id)
                        except (AttributeError, TypeError):
                            name = "User"
                        level_lines.append(f"{name} ({user_id}) {bar:<20} {level * 100:3.0f}%")
            else:
                status = "Finishing" if voice.finishing and not voice.finishing.done() else "Off"
                lines.append(f"Recording: {status}")
        self.query_one("#voice", Static).update(clean_output("\n".join(lines)))
        self.query_one("#levels", Static).update(clean_output("\n".join(level_lines)))
