"""Directory-style navigation of Discord voice destinations in the terminal."""

from dataclasses import dataclass, replace

import discord

from .destinations import explorer_voice_channels, joinable_voice_channels


@dataclass(frozen=True, slots=True)
class Entry:
    name: str
    kind: str
    id: int | None = None
    channel: discord.abc.Messageable | None = None
    via_id: bool = False
    status: str | None = None


class VoiceTree:
    def __init__(self, bot, *, include_unjoinable=False):
        self.bot = bot
        self.include_unjoinable = include_unjoinable
        self.cwd = ()
        self.private_channels = None

    @property
    def path(self):
        return self.format_path(self.cwd)

    @staticmethod
    def format_path(directory):
        # Reserved path components remain addressable by ID.
        return "/" + "/".join(
            str(entry.id) if entry.via_id or "/" in entry.name or entry.name in ("", ".", "..") else entry.name
            for entry in directory
        )

    async def entries(self, directory, *, refresh=False):
        if not directory:
            return [Entry("guilds", "guilds"), Entry("dms", "dms")]
        node = directory[-1]
        if node.kind == "guilds":
            entries = [Entry(guild.name, "guild", guild.id) for guild in self.bot.guilds]
        elif node.kind == "dms":
            if self.private_channels is None or refresh:
                try:
                    self.private_channels = await self.bot.fetch_private_channels()
                except discord.HTTPException as error:
                    raise ValueError("Discord could not list your DMs. Try again.") from error
            entries = []
            for channel in self.private_channels:
                if isinstance(channel, discord.DMChannel):
                    recipient = channel.recipient
                    name = recipient.display_name if recipient is not None else str(channel)
                elif isinstance(channel, discord.GroupChannel):
                    name = str(channel)
                else:
                    continue
                entries.append(Entry(name, "channel", channel.id, channel))
        else:
            guild_id = node.id if node.kind == "guild" else directory[-2].id
            guild = self.bot.get_guild(guild_id)
            if guild is None:
                raise ValueError("That server is no longer available. Use :cd /guilds to choose another.")
            if self.include_unjoinable:
                channel_statuses = list(explorer_voice_channels(guild))
            else:
                channel_statuses = [(channel, None) for channel in joinable_voice_channels(guild)]
            channels = [channel for channel, _ in channel_statuses]
            statuses = {channel.id: status for channel, status in channel_statuses}
            if node.kind == "guild":
                categories = {channel.category_id for channel in channels}
                entries = [Entry(category.name, "category", category.id) for category in guild.categories
                           if category.id in categories]
                category_id = None
            else:
                entries = []
                category_id = node.id
            entries.extend(
                Entry(channel.name, "channel", channel.id, channel, status=statuses.get(channel.id))
                for channel in channels if channel.category_id == category_id
            )
        if self.include_unjoinable:
            return sorted(entries, key=self._explorer_sort_key)
        return sorted(entries, key=lambda entry: (entry.channel is not None, entry.name.casefold(), entry.id or 0))

    @staticmethod
    def _explorer_sort_key(entry):
        if entry.channel is None:
            return (0, 0, entry.name.casefold(), entry.id or 0)
        try:
            population = len(entry.channel.members)
        except (AttributeError, TypeError):
            population = 0
        return (1, -population, entry.name.casefold(), entry.id or 0)

    @staticmethod
    def _match(entries, selector, *, channel=False):
        entries = [entry for entry in entries if (entry.channel is not None) == channel]
        for entry in entries:
            if entry.id is not None and str(entry.id) == selector:
                return entry
        matches = [entry for entry in entries if entry.name.casefold() == selector.casefold()]
        if len(matches) > 1:
            ids = ", ".join(str(entry.id) for entry in matches)
            raise ValueError(f"That name is ambiguous. Use an ID from :ls ({ids}).")
        if matches:
            return matches[0]
        return None

    async def directory(self, path):
        result = () if path.startswith("/") else self.cwd
        for component in filter(None, path.split("/")):
            if component == "..":
                result = result[:-1]
            elif component != ".":
                entries = await self.entries(result)
                node = self._match(entries, component)
                if node is None:
                    if self._match(entries, component, channel=True):
                        raise ValueError("That's a channel. Use join <channel name or ID> to connect.")
                    raise ValueError(f"Directory not found: {component}. Use :ls to see available entries.")
                result = (*result, replace(node, via_id=True) if str(node.id) == component else node)
        return result

    async def resolve_join(self, target):
        """Return a browser leaf; let the normal join handler process other targets."""
        explicit_path = target.startswith(("/", "guilds/", "dms/", "./", "../"))
        if not explicit_path and self.cwd and self.cwd[-1].kind in ("guild", "category", "dms"):
            match = self._match(await self.entries(self.cwd), target, channel=True)
            if match is not None:
                return match.channel
        if explicit_path or "/" in target:
            folder, _, selector = target.rpartition("/")
            folder = folder or "/"
            try:
                directory = await self.directory(folder)
            except ValueError:
                if explicit_path or self.cwd or folder.startswith("/"):
                    raise
                directory = await self.directory(f"guilds/{folder}")
            match = self._match(await self.entries(directory), selector, channel=True)
            if match is not None:
                return match.channel
            raise ValueError("Channel not found here. Use :ls to see channels or :cd to change directories.")
        return None
