# Interactive CLI History and Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add persistent interactive CLI history, robust command/path/server completion, and server-relative discovery and joining.

**Architecture:** Share an XDG-aware history path between TUI and CLI via `FileHistory`. Parse completion arguments from the first token so full multi-word fragments are preserved and routed per command. Resolve browsed server context for `discover` and root-relative join paths in existing navigation/terminal layers.

**Tech Stack:** Python, prompt_toolkit, discord.py-self, Textual, unittest.

**Spec:** `docs/superpowers/specs/2026-12-16-interactive-cli-history-design.md`

## Global Constraints

- Completion must not raise into prompt_toolkit.
- History file lives at `$XDG_STATE_HOME/vcbot/command-history` or `~/.local/state/vcbot/command-history`, mode 0600.
- CLI browse/discover filtering behavior is unchanged; only browsing-context defaults are added.

## Review Focus

- Multi-word server/category/channel paths containing spaces during completion and join resolution.
- Empty/unconfigured favorites read during completion never breaks Tab.
- Browsing a category without a selected channel still defaults `discover` to its server.
- History save failures (permissions/IO) do not prevent the CLI from running.
- `list` and `discover --sort` argument completion at partial prefixes.

---

### Task 1: Shared history and CLI persistence

**Files:**
- Modify: `vcbot/config.py`
- Modify: `vcbot/tui.py`
- Modify: `vcbot/terminal.py`
- Test: `tests/test_terminal.py`

**Interfaces:**
- Produces: `command_history_path() -> Path`; `Terminal.prepare_history() -> FileHistory`.

- [x] Add `command_history_path()` and use it in TUI `CommandInput`.
- [x] Create/touch history file with 0700 dir / 0600 file and pass `FileHistory` to `PromptSession` in `Terminal.run`.
- [x] Test history file persists submitted commands in `test_prompt_history_persists_in_the_shared_state_file`.

### Task 2: Completion and server discovery/joins

**Files:**
- Modify: `vcbot/terminal.py`
- Modify: `vcbot/navigation.py`
- Test: `tests/test_terminal.py`

**Interfaces:**
- Produces: `ConsoleCompleter.completion_discover(fragment)`, `Terminal._browsing_guild_id() -> int | None`, root-relative `VoiceTree.resolve_join`.

- [x] Preserve full argument fragments for completion and add folder/server/discover/list candidates.
- [x] Catch favorites read failures (including `TypeError`) during completion.
- [x] Default `discover` to browsed guild/category server.
- [x] Support root-relative `Server/Category/Channel` joins.
- [x] Add completion, history, discover-default, and root-relative join tests.

### Task 3: Documentation and full verification

**Files:**
- Modify: `README.md`
- Create: `docs/superpowers/specs/2026-12-16-interactive-cli-history-design.md`
- Create: `docs/superpowers/plans/2026-12-16-interactive-cli-history.md`

- [x] Document shared history, Tab completion, discover defaults, and root-relative paths.
- [ ] Run `/home/folly/.virtualenvs/vcbot/bin/python -m unittest discover -q` and verify all tests pass.
- [ ] Commit changes.
