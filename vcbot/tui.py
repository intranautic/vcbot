"""Live Textual dashboard for the connected selfbot."""

import asyncio
import io
import logging
import os
import sys
from dataclasses import replace
from pathlib import Path

from prompt_toolkit.history import FileHistory
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import Screen
from textual.theme import BUILTIN_THEMES
from textual.widget import Widget
from textual.widgets import Button, Footer, Input, Static, TextArea, Tree
from textual.widgets.text_area import Selection

from .terminal import NO_CHANNEL, Terminal, clean_output
from .transcription import LEVEL_WINDOW


class TerminalLogHandler(logging.Handler):
    """Use the current stderr so Textual can capture background logs."""

    def emit(self, record):
        try:
            print(self.format(record), file=sys.stderr)
        except Exception:
            self.handleError(record)


def _unsupported_fileno():
    raise io.UnsupportedOperation("fileno")


class OutputLog(TextArea):
    line_limit = 1000

    def __init__(self):
        super().__init__(id="output", read_only=True, highlight_cursor_line=False)
        self.pending = {False: "", True: ""}
        self.has_output = False

    def write(self, text):
        selection = self.selection
        follow = self.scroll_y >= self.max_scroll_y and selection.is_empty
        top = self.scroll_y
        self.insert(("\n" if self.has_output else "") + text, self.document.end)
        self.has_output = True

        excess = max(0, self.document.line_count - self.line_limit)
        if excess:
            top -= self.wrapped_document.location_to_offset((excess, 0)).y
            self.delete((0, 0), (excess, 0))

        # Appends must not extend a selection that ended at the old tail.
        def retained(location):
            row, column = location
            return (row - excess, column) if row >= excess else (0, 0)

        self.selection = Selection(retained(selection.start), retained(selection.end))
        self.history.clear()
        self.scroll_to(y=self.max_scroll_y if follow else max(0, top), animate=False, immediate=True)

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


class CommandInput(Input):
    BINDINGS = [
        Binding("up", "browse(-1)", show=False),
        Binding("down", "browse(1)", show=False),
        Binding("ctrl+backspace", "delete_left_word", show=False),
    ]

    def __init__(self):
        super().__init__(placeholder="help, :ls, :use <channel>, F2 pause, F3 skip, F4 clear queue", id="command")
        state_dir = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
        self.history_path = state_dir / "vcbot" / "command-history"
        self.store = FileHistory(self.history_path)
        try:
            self.entries = list(self.store.load_history_strings())[::-1]
        except OSError:
            self.entries = []
        self.position = len(self.entries)
        self.draft = ""

    def action_browse(self, step):
        end = len(self.entries)
        position = min(end, max(0, self.position + step))
        if position == self.position:
            return
        if self.position == end:
            self.draft = self.value
        self.position = position
        self.value = self.draft if position == end else self.entries[position]
        self.cursor_position = len(self.value)

    def remember(self, line):
        if not self.entries or line != self.entries[-1]:
            self.entries.append(line)
            try:
                self.history_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self.history_path.touch(mode=0o600, exist_ok=True)
                self.store.store_string(line)
            except OSError:
                self.notify("Command history is available for this session only.", severity="warning")
        self.position = len(self.entries)
        self.draft = ""


EXPLORER_MIN_WIDTH = 20
MAIN_MIN_WIDTH = 24
DASHBOARD_MIN_HEIGHT = 3
OUTPUT_MIN_HEIGHT = 3


class PaneHandle(Widget):
    """Draggable divider between two panes."""

    def __init__(self, orientation, *, id=None):
        super().__init__(id=id)
        self.orientation = orientation
        self._dragging = False
        self._last = None

    def _coordinate(self, event):
        return event.screen_x if self.orientation == "vertical" else event.screen_y

    def on_mouse_down(self, event: events.MouseDown):
        if event.button != 1:
            return
        self._dragging = True
        self._last = self._coordinate(event)
        self.capture_mouse()
        event.stop()

    def on_mouse_move(self, event: events.MouseMove):
        if not self._dragging:
            return
        current = self._coordinate(event)
        delta = current - self._last
        if delta:
            self._last = current
            self.app.resize_pane(self.orientation, delta)
        event.stop()

    def on_mouse_up(self, event: events.MouseUp):
        if not self._dragging:
            return
        self._dragging = False
        self._last = None
        self.release_mouse()
        event.stop()


class LiveScreen(Screen):
    async def _on_resize(self, event: events.Resize):
        await super()._on_resize(event)
        self.app.call_after_refresh(self.app._apply_layout)


class LiveConsole(App):
    TITLE = "vcbot · Live console"
    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("f2", "toggle_pause", "Pause/Resume"),
        ("f3", "skip_track", "Skip"),
        ("f4", "clear_queue", "Clear queue"),
        ("f5", "toggle_explorer", "Explorer"),
        Binding("ctrl+left", "narrow_explorer", "Narrow explorer", show=False, priority=True),
        Binding("ctrl+right", "widen_explorer", "Widen explorer", show=False, priority=True),
        Binding("ctrl+up", "shrink_dashboard", "Shrink dashboard", show=False, priority=True),
        Binding("ctrl+down", "grow_dashboard", "Grow dashboard", show=False, priority=True),
    ]
    CSS = """
    #gateway, #context { height: auto; padding: 0 1; }
    #workspace { height: 1fr; }
    #explorer { width: 32%; min-width: 20; border: round $primary; }
    #explorer:focus { border: round $accent; }
    #explorer-handle { width: 1; height: 100%; background: $primary; }
    #explorer-handle:hover { background: $accent; }
    #main-pane { width: 1fr; height: 1fr; }
    #dashboard { height: 10; min-height: 3; border: round $primary; padding: 0 1; }
    #dashboard Static { height: auto; }
    #dashboard-handle { width: 100%; height: 1; background: $primary; }
    #dashboard-handle:hover { background: $accent; }
    #output { height: 1fr; min-height: 3; border: round $primary; }
    #command-bar { height: auto; }
    #command { width: 1fr; }
    #copy-log { min-width: 8; width: auto; }
    """

    def __init__(self, bot, prefix):
        super().__init__()
        mocha = BUILTIN_THEMES["catppuccin-mocha"]
        theme = replace(mocha, name="catppuccin-mocha-pink", accent=mocha.primary)
        self.register_theme(theme)
        self.theme = theme.name
        self.bot = bot
        self.commands = Terminal(bot, prefix, reply=self.write_reply, include_unjoinable=True)
        self.command_task = None
        self.stop_task = None
        self.command_name = None
        self.closing = False
        self.drain_task = None
        self.explorer_fraction = 0.32
        self.dashboard_fraction = 0.32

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
        with Horizontal(id="workspace"):
            explorer = Tree("/", id="explorer")
            explorer.show_root = False
            explorer.border_title = "Voice explorer"
            yield explorer
            yield PaneHandle("vertical", id="explorer-handle")
            with Vertical(id="main-pane"):
                with VerticalScroll(id="dashboard") as dashboard:
                    dashboard.border_title = "Voice and recording"
                    yield Static(id="voice", markup=False)
                    yield Static(id="levels", markup=False)
                yield PaneHandle("horizontal", id="dashboard-handle")
                output = OutputLog()
                output.border_title = "Command replies and live output"
                output.border_subtitle = "Drag to select · Ctrl+C to copy"
                yield output
        with Horizontal(id="command-bar"):
            yield CommandInput()
            yield Button("Copy", id="copy-log", tooltip="Copy selected console output")
        yield Footer()

    def on_button_pressed(self, event: Button.Pressed):
        if event.button.id == "copy-log":
            output = self.query_one(OutputLog)
            if output.selected_text:
                output.action_copy()
            else:
                self.notify("Drag across the output to select text first.")

    async def on_mount(self):
        root = self.query_one(Tree).root
        for entry in await self.commands.tree.entries(()):
            root.add({"guilds": "Guilds", "dms": "DMs"}[entry.kind], data=(entry,))
        root.expand()
        self.query_one(Input).focus()
        self.write_reply("Tab: browse · Enter: select · :use · :quit")
        await self.refresh_status()
        self.set_interval(1, self.refresh_status)
        self.call_after_refresh(self._apply_layout)

    def get_default_screen(self) -> Screen:
        return LiveScreen(id="_default")

    def _apply_layout(self):
        try:
            workspace = self.query_one("#workspace")
            main_pane = self.query_one("#main-pane")
            explorer = self.query_one("#explorer")
            dashboard = self.query_one("#dashboard")
        except Exception:
            return
        workspace_width = workspace.size.width
        if workspace_width > 0:
            available = max(1, workspace_width - 1)
            min_fraction = min(1.0, EXPLORER_MIN_WIDTH / available)
            max_fraction = max(min_fraction, (available - MAIN_MIN_WIDTH) / available)
            self.explorer_fraction = min(max(self.explorer_fraction, min_fraction), max_fraction)
            cells = round(available * self.explorer_fraction)
            if available < EXPLORER_MIN_WIDTH + MAIN_MIN_WIDTH:
                cells = min(max(1, cells), max(1, available - 1))
            explorer.styles.width = cells
        main_height = main_pane.size.height
        if main_height > 0:
            available = max(1, main_height - 1)
            min_fraction = min(1.0, DASHBOARD_MIN_HEIGHT / available)
            max_fraction = max(min_fraction, (available - OUTPUT_MIN_HEIGHT) / available)
            self.dashboard_fraction = min(max(self.dashboard_fraction, min_fraction), max_fraction)
            cells = round(available * self.dashboard_fraction)
            if available < DASHBOARD_MIN_HEIGHT + OUTPUT_MIN_HEIGHT:
                cells = min(max(1, cells), max(1, available - 1))
            dashboard.styles.height = cells

    def resize_pane(self, orientation, delta):
        if orientation == "vertical":
            workspace = self.query_one("#workspace")
            available = max(1, workspace.size.width - 1)
            self.explorer_fraction += delta / available
        elif orientation == "horizontal":
            main_pane = self.query_one("#main-pane")
            available = max(1, main_pane.size.height - 1)
            self.dashboard_fraction += delta / available
        else:
            return
        self._apply_layout()

    def action_narrow_explorer(self):
        self.resize_pane("vertical", -2)

    def action_widen_explorer(self):
        self.resize_pane("vertical", 2)

    def action_shrink_dashboard(self):
        self.resize_pane("horizontal", -2)

    def action_grow_dashboard(self):
        self.resize_pane("horizontal", 2)

    def action_toggle_explorer(self):
        explorer = self.query_one(Tree)
        handle = self.query_one("#explorer-handle")
        explorer.display = not explorer.display
        handle.display = explorer.display
        (explorer if explorer.display else self.query_one(Input)).focus()

    def on_tree_node_expanded(self, event: Tree.NodeExpanded):
        node = event.node
        if not node.data or node.data[-1].channel is not None:
            return
        node.remove_children()
        if not self.bot.is_ready():
            node.add_leaf("Connecting… reopen when ready")
            return
        node.add_leaf("Loading…")
        self.run_worker(self.load_directory(node), group=f"directory-{node.id}", exclusive=True)

    async def load_directory(self, node):
        try:
            entries = await self.commands.tree.entries(node.data, refresh=True)
        except ValueError as error:
            node.remove_children()
            node.add_leaf(Text(clean_output(error)))
            return
        node.remove_children()
        if not entries:
            node.add_leaf("(empty)")
        for entry in entries:
            add = node.add_leaf if entry.channel is not None else node.add
            label = f"{entry.name} [{entry.status}]" if entry.status else entry.name
            add(Text(clean_output(label)), data=(*node.data, entry))

    def on_tree_node_selected(self, event: Tree.NodeSelected):
        path = event.node.data
        if not path or path[-1].channel is None:
            return
        target = "/".join(str(entry.id) if entry.id is not None else entry.kind for entry in path)
        field = self.query_one(Input)
        field.value = f"join /{target}"
        field.cursor_position = len(field.value)
        field.focus()

    def write_reply(self, text):
        self.query_one(OutputLog).write(clean_output(text))

    async def on_input_submitted(self, event: Input.Submitted):
        line = event.value.strip()
        if await self.submit_line(line):
            event.input.remember(line)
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
                now = asyncio.get_running_loop().time()
                health = recording.health(voice.speakers.values(), now)
                lines.extend(line.replace("**", "").replace("`", "") for line in health)
                try:
                    levels_by_user = voice.level_snapshot(now, include_packets=False)
                except (AttributeError, TypeError):
                    levels_by_user = {}
                if isinstance(levels_by_user, dict) and levels_by_user:
                    level_lines = ["Levels:"]
                    for user_id, window in sorted(levels_by_user.items()):
                        try:
                            if window.updated_at is None or now - window.updated_at > LEVEL_WINDOW:
                                continue
                            level = window.peak
                        except (AttributeError, TypeError):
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
