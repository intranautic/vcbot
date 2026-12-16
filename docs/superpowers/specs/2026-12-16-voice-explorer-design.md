# Voice Explorer Visibility and Resizable Layout Design

## Intent

Make the TUI voice explorer show every voice and stage channel cached for each server, rather than hiding most of them, and let the user resize the explorer, dashboard, and output panes.

## Goals

- The TUI explorer lists all server voice and stage channels, grouped by category as before.
- Channels that are not currently joinable remain visible and are labeled with the reason: `stage`, `full`, and/or `no access`.
- Missing cached guild membership (`guild.me is None`) does not blank out a server's channel list.
- Explorer width and dashboard height are resizable with draggable dividers and keyboard shortcuts.
- Pane sizes scale proportionally when the terminal is resized; F5 still hides/shows the explorer and remembers its width.

## Non-goals

- Changing `browse` or `discover` CLI filtering; those keep listing only joinable voice channels.
- Adding join support for stage channels or bypassing Discord permissions.
- Persisting pane sizes across program restarts.

## Constraints

- Keep `joinable_voice_channels(guild)` behavior unchanged for CLI consumers.
- Existing explorer selection still previews `join /...` paths.
- Use Textual widgets/events only; Textual 8.2.8 has no built-in splitter widget.
- Minimal widths/heights: explorer 20 columns, main pane 24 columns, dashboard 3 rows, output 3 rows.

## Approaches

1. Keep `joinable_voice_channels` filtering and only add resizing. Rejected: it leaves the visibility bug.
2. Add an opt-in explorer listing mode that returns all cached voice/stage channels with status labels, and add custom draggable/keyboard-resizable panes in the TUI. Chosen: fixes visibility without changing CLI behavior and keeps the change bounded.
3. Change `joinable_voice_channels` globally to return all channels. Rejected: breaks `discover`/`browse` semantics and their tests.

## Design Decisions

- `explorer_voice_channels(guild)` yields `(channel, status)` pairs for `guild.voice_channels` plus `guild.stage_channels`. Status is `None` when joinable, otherwise comma-separated reasons (`stage`, `no access`, `full`). If `guild.me` is missing, return channels with only structural statuses such as `stage`, never an empty server.
- `Entry` gains `status: str | None = None`. `VoiceTree(..., include_unjoinable=False)` defaults to existing behavior; the TUI enables it, CLI keeps default. TUI labels status-bearing entries as `name [status]`.
- TUI layout is a horizontal workspace with explorer, vertical divider handle, and main pane. Main pane is dashboard, horizontal divider handle, and output.
- `PaneHandle` captures mouse on press, resizes its pane on drag, and releases on mouse up. App bindings `ctrl+left/right` resize explorer width by 2 columns; `ctrl+down/up` grow/shrink dashboard height by 2 rows. Fractions are clamped to minimum pane sizes and reapplied on terminal resize.
- F5 hides both explorer and divider; showing restores the remembered width.
