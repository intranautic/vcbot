"""Live Textual dashboard for the connected selfbot."""

import asyncio
import logging
import sys

from textual import events, work
from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widgets import Footer, Input, RichLog, Static

from .terminal import NO_CHANNEL, Terminal, clean_output


class TerminalLogHandler(logging.Handler):
    """Use the current stderr so Textual can capture background logs."""

    def emit(self, record):
        try:
            print(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


class OutputLog(RichLog):
    def __init__(self):
        super().__init__(id="output", max_lines=1000, wrap=True)
        self.pending = {False: "", True: ""}

    def on_mount(self):
        self.begin_capture_print()

    def on_print(self, event: events.Print):
        lines = (self.pending[event.stderr] + event.text).split("\n")
        self.pending[event.stderr] = lines.pop()[-4096:]
        if lines:
            self.write(clean_output("\n".join(lines)))


class LiveConsole(App):
    TITLE = "vcbot · Live console"
    BINDINGS = [("ctrl+q", "quit", "Quit")]
    CSS = """
    #gateway, #context { height: auto; padding: 0 1; }
    #dashboard { height: auto; max-height: 45%; border: round $primary; padding: 0 1; }
    #dashboard Static { height: auto; }
    #output { height: 1fr; border: round $primary; }
    Input { dock: bottom; }
    """

    def __init__(self, bot, prefix):
        super().__init__()
        self.bot = bot
        self.commands = Terminal(bot, prefix, reply=self.write_reply)
        self.command_pending = False

    def compose(self) -> ComposeResult:
        yield Static("Discord: Connecting…", id="gateway", markup=False)
        yield Static(id="context", markup=False)
        with VerticalScroll(id="dashboard") as dashboard:
            dashboard.border_title = "Voice and recording"
            yield Static(id="voice", markup=False)
        output = OutputLog()
        output.border_title = "Command replies and live output"
        yield output
        yield Input(placeholder="Type help, :ls, :use <channel>, or a bot command", id="command")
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
        if line == ":quit":
            self.exit()
        elif line and not self.command_pending:
            self.command_pending = True
            event.input.clear()
            self.write_reply(f"> {line}")
            self.run_command(line)
        elif line:
            self.write_reply("A command is still running. Press Enter again when it finishes.")

    @work
    async def run_command(self, line):
        try:
            if not await self.commands.execute(line):
                self.exit()
        except Exception:
            logging.getLogger(__name__).exception("Console command failed")
        finally:
            self.command_pending = False
        await self.refresh_status()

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
        else:
            destination = str(voice.channel)
            if voice.guild:
                destination = f"{voice.guild.name} / {destination}"
            lines = [f"{destination} · {'Connected' if voice.is_connected() else 'Disconnected'}"]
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
            else:
                status = "Finishing" if voice.finishing and not voice.finishing.done() else "Off"
                lines.append(f"Recording: {status}")
        self.query_one("#voice", Static).update(clean_output("\n".join(lines)))
