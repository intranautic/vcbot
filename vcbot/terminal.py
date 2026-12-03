"""Interactive, in-process command console for a connected Discord client."""

import asyncio
import re
from types import SimpleNamespace

import discord
from discord.ext import commands
from prompt_toolkit import PromptSession
from prompt_toolkit.patch_stdout import patch_stdout

from .navigation import VoiceTree
from .transcription import wait_for_recordings

CHANNEL_ID = re.compile(r"[0-9]{1,20}")
CHANNEL_LINK = re.compile(
    r"https?://(?:(?:www|canary|ptb)\.)?discord(?:app)?\.com/channels/"
    r"(@me|[0-9]{1,20})/([0-9]{1,20})/?(?:[?#]\S*)?",
    re.IGNORECASE,
)
NO_CHANNEL = discord.Object(id=0)  # Local routing key; cannot collide with a Discord channel.
TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
EXPLICIT_JOIN = re.compile(r"@|<?https?://|[0-9]{1,20}\s+[0-9]{1,20}$", re.IGNORECASE)


def write_reply(text):
    # Names and transcripts may include terminal control sequences.
    print(TERMINAL_CONTROLS.sub("", str(text)))


def _terminal_label(text):
    return TERMINAL_CONTROLS.sub("", text.replace("\n", " ").replace("\t", " "))


class TerminalContext(commands.Context):
    async def send(self, content=None, *, file=None, **kwargs):
        if content is not None:
            write_reply(content)
        if file is not None:
            # The log command uses a UTF-8 attachment for long transcripts.
            try:
                write_reply(file.fp.read().decode("utf-8", errors="replace"))
            finally:
                file.close()


class Terminal:
    def __init__(self, bot, prefix):
        self.bot = bot
        self.prefix = prefix
        self.channel = NO_CHANNEL
        self.tree = VoiceTree(bot)

    async def run(self):
        await self.bot.wait_until_ready()
        session = PromptSession()
        write_reply(
            "Browse with :ls, :cd <directory>, and :pwd. Join a listed channel with join <name or ID>.\n"
            "Other local commands: help, :use <channel ID or link>, :use clear, :where, :quit."
        )
        while True:
            try:
                with patch_stdout():
                    line = await session.prompt_async(f"vcbot:{_terminal_label(self.tree.path)}> ")
            except (EOFError, KeyboardInterrupt):
                return
            if not await self.execute(line):
                return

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
            write_reply(_terminal_label(self.tree.path))
        elif control == ":use":
            await self.select_channel(args[0] if args else "")
        elif not self.bot.is_ready():
            write_reply("Discord is reconnecting. Try again when the gateway is ready.")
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
                write_reply(_terminal_label(self.tree.path))
                return
            entries = await self.tree.entries(directory, refresh=True)
        except ValueError as error:
            write_reply(str(error))
            return
        if not entries:
            write_reply("No joinable channels or subdirectories here.")
        for entry in entries:
            name = _terminal_label(entry.name)
            suffix = f"  [{entry.id}]" if entry.id is not None else ""
            if entry.channel is None:
                write_reply(f"{name}/{suffix}")
            else:
                target = str(entry.id)
                if directory != self.tree.cwd:
                    folder = "/".join(str(node.id) if node.id is not None else node.name for node in directory)
                    target = f"/{folder}/{target}"
                write_reply(f"{name}{suffix}  ({self.prefix}join {target})")

    def show_channel(self):
        if self.channel is NO_CHANNEL:
            write_reply("No Discord channel selected. Use :use, or join a server voice channel by link.")
        else:
            write_reply(f"Command channel: {self.channel} ({self.channel.id})")

    async def select_channel(self, target):
        if target == "clear":
            self.channel = NO_CHANNEL
            self.show_channel()
            return
        target = target.removeprefix("<").removesuffix(">")
        link = CHANNEL_LINK.fullmatch(target)
        if link:
            server_id, channel_id = link.groups()
        elif CHANNEL_ID.fullmatch(target):
            server_id, channel_id = None, target
        else:
            write_reply("Usage: :use <channel ID or Discord channel link> | :use clear")
            return

        channel_id = int(channel_id)
        channel = self.bot.get_channel(channel_id)
        if channel is None:
            try:
                channel = await self.bot.fetch_channel(channel_id)
            except (discord.HTTPException, discord.InvalidData):
                write_reply("Discord could not open that channel. Check the ID and your account's access.")
                return
        guild = getattr(channel, "guild", None)
        if not isinstance(channel, discord.abc.Messageable) or (
            server_id is not None and server_id.lower() != (str(guild.id) if guild else "@me")
        ):
            write_reply("Choose a text channel, voice channel chat, thread, or DM that matches the link.")
            return
        self.channel = channel
        self.show_channel()

    async def invoke(self, line):
        if line.startswith(self.prefix) and line.split(maxsplit=1)[0] not in self.bot.all_commands:
            line = line[len(self.prefix):].lstrip()
        if not line:
            return
        name, *args = line.split(maxsplit=1)
        if name == "join" and args and not EXPLICIT_JOIN.match(args[0]):
            target = args[0]
            mention = re.fullmatch(r"<#([0-9]{1,20})>", target)
            try:
                channel = await self.tree.resolve_join(mention[1] if mention else target)
            except ValueError as error:
                write_reply(str(error))
                return
            if channel is not None:
                self.channel = channel
                # Guild joins use IDs; a private call joins the selected conversation.
                line = f"join {channel.guild.id} {channel.id}" if isinstance(channel, discord.VoiceChannel) else "join"
        guild = getattr(self.channel, "guild", None)
        # discord.py-self expects a message-shaped source for argument parsing.
        # It stays in memory; TerminalContext.send never uses the Discord HTTP API.
        message = SimpleNamespace(
            id=0, content=self.prefix + line, channel=self.channel, guild=guild,
            author=(guild.me if guild else None) or self.bot.user,
            attachments=[], created_at=discord.utils.utcnow(), edited_at=None, _state=self.bot._connection,
        )
        ctx = await self.bot.get_context(message, cls=TerminalContext)
        if ctx.command is None:
            if ctx.invoked_with:
                write_reply("Unknown command. Type help to list commands.")
            return
        await self.bot.invoke(ctx)


async def run_terminal(bot, token, prefix):
    """Run the gateway and console on one event loop until either ends."""
    async with bot:
        gateway = asyncio.create_task(bot.start(token))
        console = asyncio.create_task(Terminal(bot, prefix).run())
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
                await wait_for_recordings()
