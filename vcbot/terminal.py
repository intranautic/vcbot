"""Interactive, in-process command console for a connected Discord client."""

import asyncio
import posixpath
import re
from types import SimpleNamespace

import discord
from discord.ext import commands
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout

from .config import command_history_path
from .destinations import read_favorites
from .navigation import VoiceTree

CHANNEL_ID = re.compile(r"[0-9]{1,20}")
CHANNEL_LINK = re.compile(
    r"https?://(?:(?:www|canary|ptb)\.)?discord(?:app)?\.com/channels/"
    r"(@me|[0-9]{1,20})/([0-9]{1,20})/?(?:[?#]\S*)?",
    re.IGNORECASE,
)
NO_CHANNEL = discord.Object(id=0)  # Local routing key; cannot collide with a Discord channel.
TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
EXPLICIT_JOIN = re.compile(r"@|<?https?://|[0-9]{1,20}\s+[0-9]{1,20}$", re.IGNORECASE)


def clean_output(text):
    # Names and transcripts may include terminal control sequences.
    return TERMINAL_CONTROLS.sub("", str(text))


def write_reply(text):
    print(clean_output(text))


def _terminal_label(text):
    return TERMINAL_CONTROLS.sub("", text.replace("\n", " ").replace("\t", " "))


class TerminalContext(commands.Context):
    reply = staticmethod(write_reply)
    joined_channel = None

    async def send(self, content=None, *, file=None, **kwargs):
        if content is not None:
            self.reply(content)
        if file is not None:
            # The log command uses a UTF-8 attachment for long transcripts.
            try:
                self.reply(file.fp.read().decode("utf-8", errors="replace"))
            finally:
                file.close()


class ConsoleCompleter(Completer):
    """Complete local controls, tree paths, joins, and favorite aliases."""

    def __init__(self, console):
        self.console = console

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        try:
            if " " not in text and "\t" not in text:
                lead = ""
                base = text
                if self.console.prefix and text.startswith(self.console.prefix):
                    lead = self.console.prefix
                    base = text[len(lead):]
                for name in self.console.completion_commands():
                    if name.casefold().startswith(base.casefold()):
                        yield Completion(lead + name, start_position=-len(text))
                return
            match = re.match(r"\s*(\S+)[ \t]+(.*)$", text, re.S)
            if not match:
                return
            command = match.group(1).removeprefix(self.console.prefix)
            fragment = match.group(2)
            if command in (":cd", ":ls"):
                candidates = self.console.completion_paths(fragment)
            elif command == "join":
                candidates = self.console.completion_joins(fragment)
            elif command == "discover":
                candidates = self.console.completion_discover(fragment)
            elif command == "list":
                candidates = ["dms", "servers"]
            elif command == "favorite":
                action, separator, alias_fragment = fragment.partition(" ")
                if not separator:
                    return
                if action not in ("remove", "rm"):
                    return
                candidates = self.console.completion_favorites(at=False)
                start = -len(alias_fragment)
                folded = alias_fragment.casefold()
                seen = set()
                for candidate in candidates:
                    if candidate in seen or not candidate.casefold().startswith(folded):
                        continue
                    seen.add(candidate)
                    yield Completion(candidate, start_position=start)
                return
            else:
                return
            seen = set()
            folded = fragment.casefold()
            for candidate in candidates:
                if candidate in seen or not candidate.casefold().startswith(folded):
                    continue
                seen.add(candidate)
                yield Completion(candidate, start_position=-len(fragment))
        except Exception:
            # Completion is a convenience and must never break the prompt.
            return


class Terminal:
    def __init__(self, bot, prefix, *, reply=write_reply, include_unjoinable=False):
        self.bot = bot
        self.prefix = prefix
        self.channel = NO_CHANNEL
        self.tree = VoiceTree(bot, include_unjoinable=include_unjoinable)
        self.reply = reply
        self._dir_cache = {}
        self._command_names = None
        self._prefetched = set()
        self._prefetch_tasks = {}

    def prepare_history(self):
        path = command_history_path()
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            path.touch(mode=0o600, exist_ok=True)
        except OSError:
            pass
        return FileHistory(path)

    async def run(self):
        await self.bot.wait_until_ready()
        session = PromptSession(
            completer=ConsoleCompleter(self),
            complete_while_typing=True,
            history=self.prepare_history(),
        )
        try:
            entries = await self.tree.entries(self.tree.cwd)
        except (ValueError, discord.HTTPException):
            entries = []
        self.cache_directory(self.tree.cwd, entries)
        self.schedule_prefetch(self.tree.cwd, entries)
        self.reply(
            "Browse with :ls, :cd <directory>, and :pwd. Join a listed channel with join <name or ID>.\n"
            "Tab completes commands, paths, and server names; Up/Down recalls saved history.\n"
            "Other local commands: help, :use <channel ID or link>, :use clear, :where, :quit."
        )
        try:
            while True:
                try:
                    with patch_stdout():
                        line = await session.prompt_async(f"vcbot:{_terminal_label(self.tree.path)}> ")
                except (EOFError, KeyboardInterrupt):
                    return
                if not await self.execute(line):
                    return
        finally:
            await self._cancel_prefetch()

    async def execute(self, line):
        """Run one input line. Return False when the console should exit."""
        line = line.strip()
        if not line:
            return True
        control, *args = line.split(maxsplit=1)
        if line == ":quit":
            return False
        if line == ":where":
            self.show_channel()
        elif line == ":pwd":
            self.reply(_terminal_label(self.tree.path))
        elif control == ":use":
            await self.select_channel(args[0] if args else "")
        elif not self.bot.is_ready():
            self.reply("Discord is connecting or reconnecting. Try again when the gateway is ready.")
        elif control in (":ls", ":cd"):
            await self.navigate(control, args[0] if args else "")
        else:
            await self.invoke(line)
        return True

    async def navigate(self, control, path):
        try:
            directory = await self.tree.directory(path or ("/" if control == ":cd" else "."))
            if control == ":cd":
                self.tree.cwd = directory
                if directory and directory[-1].kind != "dms":
                    try:
                        entries = await self.tree.entries(directory)
                    except (ValueError, discord.HTTPException):
                        entries = []
                    self.cache_directory(directory, entries)
                    self.schedule_prefetch(directory, entries)
                self.reply(_terminal_label(self.tree.path))
                return
            entries = await self.tree.entries(directory, refresh=True)
            self.cache_directory(directory, entries)
            self.schedule_prefetch(directory, entries)
        except ValueError as error:
            self.reply(str(error))
            return
        if not entries:
            self.reply("No joinable channels or subdirectories here.")
        for entry in entries:
            name = _terminal_label(entry.name)
            suffix = f"  [{entry.id}]" if entry.id is not None else ""
            if entry.channel is None:
                self.reply(f"{name}/{suffix}")
            else:
                target = str(entry.id)
                if directory != self.tree.cwd:
                    folder = "/".join(str(node.id) if node.id is not None else node.name for node in directory)
                    target = f"/{folder}/{target}"
                self.reply(f"{name}{suffix}  ({self.prefix}join {target})")

    def cache_directory(self, directory, entries):
        """Remember one directory's entry names and IDs for prompt completion."""
        key = posixpath.normpath(VoiceTree.format_path(directory))
        tokens = [".", ".."] if directory else []
        for entry in entries:
            suffix = "" if entry.channel is not None else "/"
            tokens.append(entry.name + suffix)
            if entry.id is not None:
                tokens.append(str(entry.id) + suffix)
        self._dir_cache[key] = sorted(set(tokens), key=str.casefold)
        return tokens

    @staticmethod
    def _prefetch_key(directory):
        return posixpath.normpath(VoiceTree.format_path(directory))

    async def prefetch_nested(self, directory, *, depth):
        """Cache one directory and its subdirectories for path completion."""
        if depth <= 0:
            return
        key = self._prefetch_key(directory)
        if key in self._prefetched:
            return
        self._prefetched.add(key)
        try:
            entries = await self.tree.entries(directory)
        except (ValueError, discord.HTTPException):
            self._prefetched.discard(key)
            return
        self.cache_directory(directory, entries)
        if depth <= 1:
            return
        children = [
            (*directory, entry) for entry in entries
            if entry.channel is None and not (entry.kind == "dms" and self.tree.private_channels is None)
        ]
        await asyncio.gather(
            *(self.prefetch_nested(child, depth=depth - 1) for child in children),
            return_exceptions=True,
        )

    def schedule_prefetch(self, directory, entries, *, depth=3):
        """Warm nested completion data without delaying the prompt."""
        for entry in entries:
            if entry.channel is not None:
                continue
            if entry.kind == "dms" and self.tree.private_channels is None:
                continue
            child = (*directory, entry)
            key = self._prefetch_key(child)
            if key in self._prefetched or key in self._prefetch_tasks:
                continue
            task = asyncio.create_task(self.prefetch_nested(child, depth=depth))
            self._prefetch_tasks[key] = task
            task.add_done_callback(lambda _, key=key: self._prefetch_tasks.pop(key, None))

    async def _cancel_prefetch(self):
        tasks = list(self._prefetch_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._prefetch_tasks.clear()

    def completion_commands(self):
        if self._command_names is None:
            names = {":cd", ":ls", ":pwd", ":quit", ":use", ":where"}
            names.update(
                name
                for name, command in self.bot.all_commands.items()
                if not command.extras.get("discord_only")
            )
            self._command_names = sorted(names)
        return self._command_names

    def completion_favorites(self, *, at=True):
        user = self.bot.user
        if user is None:
            return []
        try:
            favorites = read_favorites(user.id)
        except (ValueError, OSError, TypeError):
            return []
        return [f"@{alias}" if at else alias for alias in sorted(favorites, key=str.casefold)]

    def _completion_directory(self, fragment):
        current = posixpath.normpath(self.tree.path)
        if "/" not in fragment:
            return current, ""
        parent = fragment[:fragment.rfind("/")]
        prefix = fragment[:fragment.rfind("/") + 1]
        if fragment.startswith("/"):
            directory = posixpath.normpath("/" + parent.lstrip("/")) if parent else "/"
        else:
            directory = posixpath.normpath(posixpath.join(current, parent)) if parent else current
        return directory, prefix

    def completion_paths(self, fragment):
        directory, prefix = self._completion_directory(fragment)
        return [prefix + token for token in self._dir_cache.get(directory, ())]

    def completion_joins(self, fragment):
        candidates = self.completion_paths(fragment)
        if "/" not in fragment:
            candidates += self.completion_favorites()
        return candidates

    def completion_discover(self, fragment):
        servers = sorted(
            {guild.name for guild in self.bot.guilds if guild.name},
            key=str.casefold,
        )
        lowered = fragment.casefold()
        if fragment.startswith("--sort"):
            remainder = fragment[len("--sort"):]
            if not remainder:
                return ["--sort"]
            if not remainder[0].isspace():
                return []
            spacing_len = len(remainder) - len(remainder.lstrip())
            spacing = remainder[:spacing_len]
            query = remainder[spacing_len:].casefold()
            return [
                f"--sort{spacing}{name}"
                for name in servers
                if name.casefold().startswith(query)
            ]
        if "--sort".startswith(lowered):
            return ["--sort"]
        return [name for name in servers if name.casefold().startswith(lowered)]

    def show_channel(self):
        if self.channel is NO_CHANNEL:
            self.reply("No Discord channel selected. Voice commands use the sole active connection, if there is one.")
        else:
            self.reply(f"Command channel: {self.channel} ({self.channel.id})")

    async def select_channel(self, target):
        if target == "clear":
            self.channel = NO_CHANNEL
            self.show_channel()
            return
        if not self.bot.is_ready():
            self.reply("Discord is connecting or reconnecting. Try again when the gateway is ready.")
            return
        target = target.removeprefix("<").removesuffix(">")
        link = CHANNEL_LINK.fullmatch(target)
        if link:
            server_id, channel_id = link.groups()
        elif CHANNEL_ID.fullmatch(target):
            server_id, channel_id = None, target
        else:
            self.reply("Usage: :use <channel ID or Discord channel link> | :use clear")
            return

        channel_id = int(channel_id)
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_id)
            except (discord.HTTPException, discord.InvalidData):
                self.reply("Discord could not open that channel. Check the ID and your account's access.")
                return
        guild = getattr(channel, "guild", None)
        if not isinstance(channel, discord.abc.Messageable) or (
            server_id is not None and server_id.lower() != (str(guild.id) if guild else "@me")
        ):
            self.reply("Choose a text channel, voice channel chat, thread, or DM that matches the link.")
            return
        self.channel = channel
        self.show_channel()

    def _browsing_guild_id(self):
        cwd = self.tree.cwd
        if not cwd:
            return None
        if cwd[-1].kind == "guild":
            return cwd[-1].id
        if len(cwd) >= 2 and cwd[-1].kind == "category" and cwd[-2].kind == "guild":
            return cwd[-2].id
        return None

    async def invoke(self, line):
        if line.startswith(self.prefix) and line.split(maxsplit=1)[0] not in self.bot.all_commands:
            line = line[len(self.prefix):].lstrip()
        if not line:
            return
        name, *args = line.split(maxsplit=1)
        if name == "discover" and not getattr(self.channel, "guild", None):
            raw = args[0].strip() if args else ""
            tokens = raw.split()
            if all(token == "--sort" for token in tokens):
                guild_id = self._browsing_guild_id()
                if guild_id is not None:
                    flag = "--sort " if "--sort" in tokens else ""
                    line = f"discover {flag}{guild_id}"
        channel = None
        if name == "join" and args and not EXPLICIT_JOIN.match(args[0]):
            target = args[0]
            mention = re.fullmatch(r"<#([0-9]{1,20})>", target)
            try:
                channel = await self.tree.resolve_join(mention[1] if mention else target)
            except ValueError as error:
                self.reply(str(error))
                return
            if channel is not None:
                # Guild joins use IDs; a private call joins the selected conversation.
                line = f"join {channel.guild.id} {channel.id}" if isinstance(channel, discord.VoiceChannel) else "join"
        ctx = await self.command_context(line, channel=channel)
        if ctx.command is None:
            if ctx.invoked_with:
                self.reply("Unknown command. Type help to list commands.")
            return
        await self.bot.invoke(ctx)
        if ctx.joined_channel is not None:
            self.channel = ctx.joined_channel

    async def command_context(self, line="", *, channel=None):
        if channel is None:
            channel = self.channel
        guild = getattr(channel, "guild", None)
        # discord.py-self expects a message-shaped source for argument parsing.
        # It stays in memory; TerminalContext.send never uses the Discord HTTP API.
        message = SimpleNamespace(
            id=0, content=self.prefix + line, channel=channel, guild=guild,
            author=(guild.me if guild else None) or self.bot.user,
            attachments=[], created_at=discord.utils.utcnow(), edited_at=None, _state=self.bot._connection,
        )
        ctx = await self.bot.get_context(message, cls=TerminalContext)
        if ctx.command is not None and ctx.command.extras.get("discord_only"):
            ctx.command = None
        ctx.reply = self.reply
        return ctx


async def run_terminal(bot, token, prefix, *, run_console=None):
    """Run the gateway and console on one event loop until either ends."""
    async with bot:
        gateway = asyncio.create_task(bot.start(token))
        runner = Terminal(bot, prefix).run if run_console is None else run_console
        console = asyncio.create_task(runner())
        try:
            done, _ = await asyncio.wait((gateway, console), return_when=asyncio.FIRST_COMPLETED)
            if gateway in done:
                await gateway
            if console in done:
                await console
        finally:
            console.cancel()
            await asyncio.gather(console, return_exceptions=True)
            try:
                await bot.close()
            finally:
                gateway.cancel()
                await asyncio.gather(gateway, return_exceptions=True)
