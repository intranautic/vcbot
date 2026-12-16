# Interactive CLI History and Discovery Design

## Intent

Make `--interactive` comfortable for repeated use: persistent command history,
working Tab completion that handles multi-word names, and server discovery/join
flows that do not require copying server IDs.

## Goals

- Save CLI history to the same XDG-aware state file as the TUI and restore it
  across sessions.
- Complete control commands, bot commands, browse paths, join folders and
  favorites, `list` arguments, and `discover` server names and `--sort`.
- Preserve spaces in multi-word paths and server names during completion.
- Let `discover` default to the server currently being browsed.
- Allow root-relative join paths such as `Server/Category/Channel` without the
  leading `guilds/`.

## Non-goals

- Changing Discord API behavior or chat command syntax.
- Changing TUI commands or layout.

## Approach

- Centralize `command_history_path()` in `vcbot/config.py` and use
  `prompt_toolkit.history.FileHistory` in both TUI and CLI, creating the file
  with restrictive permissions.
- Rewrite `ConsoleCompleter` argument parsing around the first command token,
  keeping the full remaining fragment (including spaces), then route by command.
- Resolve the browsed guild from `Terminal.tree.cwd` in `Terminal.invoke` when
  `discover` has no explicit server; the command handler already accepts IDs.
- Extend `VoiceTree.resolve_join` so paths containing `/` resolve from root too,
  falling back to `guilds/<path>` for server-relative input.

## Constraints

- Completion must never raise into prompt_toolkit.
- Existing chat commands, TUI behavior, and CLI browse filtering remain intact.
- CLI and TUI share history state but complete independently.
