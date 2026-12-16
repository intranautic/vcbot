# Voice Explorer Visibility and Resizable Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show all cached voice/stage channels in the TUI explorer with non-joinable status labels, and make the explorer/dashboard panes resizable.

**Architecture:** Add an opt-in `explorer_voice_channels` listing path used only by the TUI's `VoiceTree`, carry a status string on `Entry`, and label entries in the tree. Replace the fixed explorer/dashboard sizes with fraction-backed layout calculations and two custom draggable `PaneHandle` widgets plus Ctrl+arrow bindings.

**Tech Stack:** Python 3.14, discord.py-self 2.1.0, Textual 8.2.8, unittest.

**Spec:** `docs/superpowers/specs/2026-12-16-voice-explorer-design.md`

## Global Constraints

- `joinable_voice_channels` behavior and CLI `browse`/`discover` results must remain unchanged.
- Explorer min width 20, main pane min width 24, dashboard min height 3, output min height 3.
- Existing explorer preview tests and F5 toggle behavior must keep passing.
- Use `/home/folly/.virtualenvs/vcbot/bin/python -m unittest` (pytest is not installed).

## Review Focus

- A guild with `me is None` must still show its channels rather than looking empty.
- Stage channels and channels failing view/connect or capacity checks must appear with accurate status labels.
- Keyboard shortcuts must work while the command input has focus (priority bindings).
- Very narrow/short terminals must clamp panes without crashes.
- Hiding/showing the explorer must hide/show its divider and restore width.

---

### Task 1: Explorer listing mode with statuses

**Files:**
- Modify: `vcbot/destinations.py`
- Modify: `vcbot/navigation.py`
- Modify: `vcbot/terminal.py`
- Test: `tests/test_tui.py`, `tests/test_terminal.py`

**Interfaces:**
- Consumes: existing `Entry`, `VoiceTree.entries`, `Terminal`.
- Produces: `explorer_voice_channels(guild) -> Iterator[tuple[channel, str | None]]`; `Entry.status: str | None = None`; `VoiceTree(bot, *, include_unjoinable=False)`; `Terminal(..., include_unjoinable=False)`.

- [ ] **Step 1: Write failing tests**

In `tests/test_tui.py`, add `test_explorer_lists_locked_full_and_stage_channels` constructing a guild with `me=object()`, categories, voice channels (normal, hidden with `view_channel=False`, full with `user_limit=1` and one member), and a stage channel (`type=discord.ChannelType.stage_voice`). In `LiveConsole` build `Terminal(bot, "!", reply=app.write_reply, include_unjoinable=True)` (or instantiate app with configured bot) and expand Guilds/Server/category; assert all four channel names appear, labels contain `[no access]`, `[full]`, `[stage]`, and selecting the hidden channel still previews its `join /guilds/...` path. Also add a test that `explorer_voice_channels` yields channels when `guild.me` is `None` (status only structural).

- [ ] **Step 2: Run tests and confirm failure**

Run: `/home/folly/.virtualenvs/vcbot/bin/python -m unittest tests.test_tui -v`
Expected: FAIL on missing `explorer_voice_channels`/`include_unjoinable` or missing channels/labels.

- [ ] **Step 3: Implement**

In `vcbot/destinations.py` add `import discord` and:

```python
def _channel_statuses(guild, channel) -> list[str]:
    statuses = []
    if isinstance(channel, discord.StageChannel) or getattr(channel, "type", None) == discord.ChannelType.stage_voice:
        statuses.append("stage")
    member = guild.me
    if member is None:
        return statuses
    permissions = channel.permissions_for(member)
    if not (permissions.view_channel and permissions.connect):
        statuses.append("no access")
    elif channel.user_limit and len(channel.members) >= channel.user_limit:
        if not permissions.move_members and member not in channel.members:
            statuses.append("full")
    return statuses


def explorer_voice_channels(guild):
    stage_channels = list(getattr(guild, "stage_channels", ()) or ())
    for channel in [*guild.voice_channels, *stage_channels]:
        statuses = _channel_statuses(guild, channel)
        yield channel, ", ".join(statuses) or None
```

In `vcbot/navigation.py`: add `status: str | None = None` to `Entry`; import `explorer_voice_channels`; add `include_unjoinable` keyword to `VoiceTree.__init__`; in `entries`, choose:
```python
if self.include_unjoinable:
    channel_statuses = list(explorer_voice_channels(guild))
else:
    channel_statuses = [(channel, None) for channel in joinable_voice_channels(guild)]
channels = [channel for channel, _ in channel_statuses]
statuses = {channel.id: status for channel, status in channel_statuses}
```
and when creating channel entries pass `status=statuses.get(channel.id)`. In `vcbot/terminal.py` add `include_unjoinable: bool = False` keyword and pass it to `VoiceTree(bot, include_unjoinable=include_unjoinable)`.

In `vcbot/tui.py` pass `include_unjoinable=True` when creating `Terminal`, and in `load_directory` label entries with `f"{entry.name} [{entry.status}]"` when `entry.status` else `entry.name` before `clean_output`.

- [ ] **Step 4: Run tests**

Run: `/home/folly/.virtualenvs/vcbot/bin/python -m unittest tests.test_tui tests.test_terminal -v`
Expected: PASS (existing CLI browse filtering tests still pass).

- [ ] **Step 5: Commit**

`git add vcbot/destinations.py vcbot/navigation.py vcbot/terminal.py vcbot/tui.py tests/test_tui.py tests/test_terminal.py && git commit -m "show all cached voice and stage channels in the TUI explorer"`

---

### Task 2: Resizable panes

**Files:**
- Modify: `vcbot/tui.py`
- Test: `tests/test_tui.py`

**Interfaces:**
- Consumes: Task 1 `VoiceTree`/`Explorer` TUI setup.
- Produces: `PaneHandle(orientation: str, *, id: str | None = None)`; `LiveConsole.resize_pane(orientation: str, delta: int)`; `LiveConsole._apply_layout()`; bindings `ctrl+left/right/up/down`.

- [ ] **Step 1: Write failing tests**

Add tests in `tests/test_tui.py` using `async with app.run_test(size=(120, 40))`:
- `test_explorer_and_dashboard_resize_with_keyboard`: record `explorer.size.width` and `dashboard.size.height`; `await pilot.press("ctrl+right")` increases explorer width; `ctrl+left` decreases it; `ctrl+down` increases dashboard height; `ctrl+up` decreases it.
- `test_resizing_clamps_to_minimums_and_hidden_explorer_keeps_width`: focus command input, repeatedly `ctrl+left`; explorer width never below 20 and main pane not collapsed; press `f5` and assert explorer and `#explorer-handle` hidden; press `f5` and width restored.
- `test_explorer_and_dashboard_drag_handles_resize`: drag via the handle mouse handlers or `pilot.mouse_down`/`mouse_up`/`mouse_move` (use `pilot.mouse_down(handle, ...)`, or construct `events.MouseDown`/`MouseMove` with coordinates on the handle) and assert width/height changed.

- [ ] **Step 2: Run tests and confirm failure**

Run: `/home/folly/.virtualenvs/vcbot/bin/python -m unittest tests.test_tui -v`
Expected: FAIL on missing handles/bindings/layout behavior.

- [ ] **Step 3: Implement layout**

In `vcbot/tui.py`:
- Add constants `EXPLORER_MIN_WIDTH = 20`, `MAIN_MIN_WIDTH = 24`, `DASHBOARD_MIN_HEIGHT = 3`, `OUTPUT_MIN_HEIGHT = 3`.
- Add `PaneHandle(Widget)` with `orientation: str`, `can_focus = False`, stores `_dragging`/`_last`; mouse down (button 1) captures mouse and records `screen_x`/`screen_y`; mouse move while dragging calls `self.app.resize_pane(self.orientation, delta)`, updates `_last`; mouse up/release releases mouse and clears state; stop events.
- In `LiveConsole.__init__`, set `self.explorer_fraction = 0.32`, `self.dashboard_fraction = 0.32`; create `Terminal(..., include_unjoinable=True)`.
- Compose `Horizontal(id="workspace")` with `Tree #explorer`, `PaneHandle("vertical", id="explorer-handle")`, and `Vertical(id="main-pane")` containing `VerticalScroll #dashboard`, `PaneHandle("horizontal", id="dashboard-handle")`, and `OutputLog #output`.
- Update CSS: remove `max-width: 42`; `#workspace { height: 1fr; }`; `#explorer { width: 32%; min-width: 20; border: round $primary; }`; `#explorer-handle { width: 1; height: 100%; background: $primary; }` + hover; `#main-pane { width: 1fr; height: 1fr; }`; `#dashboard { height: 32%; min-height: 3; border: round $primary; padding: 0 1; }`; `#dashboard-handle { width: 100%; height: 1; background: $primary; }` + hover; `#output { height: 1fr; min-height: 3; border: round $primary; }`.
- Implement `_apply_layout` computing available sizes from workspace/main-pane, clamping `explorer_fraction`/`dashboard_fraction` to minimums, and setting `explorer.styles.width` and `dashboard.styles.height` to cell counts.
- Implement `resize_pane(orientation, delta)` adjusting fraction by `delta / container_size`, clamping feasible range, then `_apply_layout`.
- Override `on_resize` to `_apply_layout`; schedule `self.call_after_refresh(self._apply_layout)` in `on_mount`.
- Add priority, hidden bindings: `ctrl+left` narrow explorer, `ctrl+right` widen explorer (2 cols each), `ctrl+up` shrink dashboard, `ctrl+down` grow dashboard (2 rows each). Actions call `resize_pane`.
- `action_toggle_explorer` toggles display of both `#explorer` and `#explorer-handle`.

- [ ] **Step 4: Run tests**

Run: `/home/folly/.virtualenvs/vcbot/bin/python -m unittest tests.test_tui -v`
Expected: PASS.

- [ ] **Step 5: Commit**

`git add vcbot/tui.py tests/test_tui.py && git commit -m "add resizable explorer and dashboard panes to the TUI"`

---

### Task 3: Docs and full verification

**Files:**
- Modify: `README.md`
- Test: full unittest suite

- [ ] **Step 1: Update README TUI section** to mention all voice/stage channels are listed with `[stage]`/`[full]`/`[no access]` labels and that dividers can be dragged or resized with Ctrl+Left/Right/Up/Down.
- [ ] **Step 2: Run full tests**

Run: `/home/folly/.virtualenvs/vcbot/bin/python -m unittest discover -v`
Expected: PASS.

- [ ] **Step 3: Commit docs**

`git add README.md && git commit -m "document explorer channel labels and resizable panes"`
