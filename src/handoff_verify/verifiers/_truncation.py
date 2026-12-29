"""Relevance check for truncated tool outputs used by pointer and quote verifiers."""

from __future__ import annotations

from handoff_verify.models import CommandEvent, FileReadEvent, ParsedTranscript
from handoff_verify.verifiers._paths import normalize_path, paths_match

_LISTING_ONLY_SEARCH_TOOLS = frozenset({"glob", "ls", "list_dir", "find_by_name"})
# Truncations requested by the agent itself (e.g. `| head -n 1` or `head_limit=5`) mean the
# agent never received the dropped lines; only harness/log truncation makes a claim undecided.
_SELF_LIMITED_REASON_PREFIXES = (
    "result limit (",
    "grep results paginated",
    "search tool error encountered",
)


def _is_log_truncated(truncated: bool, reason: str | None) -> bool:
    if not truncated:
        return False
    if not reason:
        return True
    low = reason.lower()
    return not any(low.startswith(prefix) for prefix in _SELF_LIMITED_REASON_PREFIXES)


def _command_has_output(cmd: CommandEvent) -> bool:
    return bool(cmd.stdout.strip() or cmd.stderr.strip() or cmd.raw_output.strip())


def _is_full_untruncated_read(r: FileReadEvent) -> bool:
    return (
        r.has_result
        and not r.is_error
        and not r.truncated
        and r.offset in (None, 0, 1)
        and r.limit is None
        and r.start_line in (None, 1)
    )


def _search_root_covers_file(
    root: str,
    claimed_file: str,
    norm_claimed: str,
    base_dirs: tuple[str, ...],
) -> bool:
    norm_root = normalize_path(root, base_dirs=base_dirs).rstrip("/")
    if norm_root in ("", ".", "/"):
        return True
    if paths_match(claimed_file, root, base_dirs=base_dirs):
        return True
    return norm_claimed == norm_root or norm_claimed.startswith(f"{norm_root}/")


def relevant_truncated_events(
    transcript: ParsedTranscript,
    *,
    claimed_file: str | None = None,
    base_dirs: tuple[str, ...] = (),
) -> list[dict[str, object]]:
    """Return log-truncated outputs that could have contained missing evidence for a claim.

    One-sentence rule: a log-truncated output counts only if the cited file was not already
    read in full without truncation, and the output is either a truncated read of that file
    or a log-truncated output (including failed commands with cut output) from the current
    user turn whose scope does not exclude the file.
    """
    turn_start = transcript.last_user_after_event_index

    def in_current_turn(event_index: int) -> bool:
        return turn_start is None or event_index > turn_start

    matches: dict[int, dict[str, object]] = {}

    def record(event_index: int, tool_name: str, reason: str | None) -> None:
        if event_index not in matches:
            matches[event_index] = {
                "event_index": event_index,
                "tool_name": tool_name,
                "reason": reason or "truncated",
            }

    if claimed_file is None:
        for c in transcript.commands:
            if (
                c.has_result
                and _command_has_output(c)
                and _is_log_truncated(c.truncated, c.truncation_reason)
                and in_current_turn(c.event_index)
            ):
                record(c.event_index, c.tool_name, c.truncation_reason)
        for ev in list(transcript.searches) + list(transcript.file_reads) + list(transcript.events):
            if (
                ev.has_result
                and not ev.is_error
                and _is_log_truncated(ev.truncated, ev.truncation_reason)
                and in_current_turn(ev.event_index)
            ):
                record(ev.event_index, ev.tool_name, ev.truncation_reason)
        return [matches[idx] for idx in sorted(matches)]

    latest_edit_idx = max(
        (
            e.event_index
            for e in transcript.file_edits
            if e.has_result
            and not e.is_error
            and e.file_path
            and paths_match(claimed_file, e.file_path, base_dirs=base_dirs)
        ),
        default=None,
    )
    if any(
        _is_full_untruncated_read(r)
        and r.file_path
        and paths_match(claimed_file, r.file_path, base_dirs=base_dirs)
        and (latest_edit_idx is None or r.event_index > latest_edit_idx)
        for r in transcript.file_reads
    ):
        return []

    norm_claimed = normalize_path(claimed_file, base_dirs=base_dirs)
    read_files_by_idx: dict[int, list[str]] = {}
    specialized_indices: set[int] = set()

    for r in transcript.file_reads:
        specialized_indices.add(r.event_index)
        if not r.has_result or r.is_error:
            continue
        if r.file_path:
            read_files_by_idx.setdefault(r.event_index, []).append(r.file_path)
        if (
            _is_log_truncated(r.truncated, r.truncation_reason)
            and r.file_path
            and paths_match(claimed_file, r.file_path, base_dirs=base_dirs)
        ):
            record(r.event_index, r.tool_name, r.truncation_reason)

    for e in transcript.file_edits:
        specialized_indices.add(e.event_index)

    for s in transcript.searches:
        specialized_indices.add(s.event_index)
        if (
            not s.has_result
            or s.is_error
            or not _is_log_truncated(s.truncated, s.truncation_reason)
            or not in_current_turn(s.event_index)
        ):
            continue
        if s.tool_name.lower() in _LISTING_ONLY_SEARCH_TOOLS:
            continue
        roots = s.search_paths or ([s.search_path] if s.search_path else [])
        if not roots or any(
            _search_root_covers_file(root, claimed_file, norm_claimed, base_dirs) for root in roots
        ):
            record(s.event_index, s.tool_name, s.truncation_reason)

    for c in transcript.commands:
        specialized_indices.add(c.event_index)
        if (
            not c.has_result
            or not _command_has_output(c)
            or not _is_log_truncated(c.truncated, c.truncation_reason)
            or not in_current_turn(c.event_index)
        ):
            continue
        explicit_files = read_files_by_idx.get(c.event_index)
        if explicit_files:
            if any(paths_match(claimed_file, fp, base_dirs=base_dirs) for fp in explicit_files):
                record(c.event_index, c.tool_name, c.truncation_reason)
        else:
            record(c.event_index, c.tool_name, c.truncation_reason)

    for ev in transcript.events:
        if (
            ev.event_index not in specialized_indices
            and ev.has_result
            and not ev.is_error
            and _is_log_truncated(ev.truncated, ev.truncation_reason)
            and in_current_turn(ev.event_index)
        ):
            record(ev.event_index, ev.tool_name, ev.truncation_reason)

    return [matches[idx] for idx in sorted(matches)]


def format_truncated_tools(items: list[dict[str, object]]) -> str:
    """Summarize matching truncated tool calls for an info message."""
    labels = [f"{item['tool_name']}#{item['event_index']}" for item in items[:3]]
    if len(items) > 3:
        labels.append(f"+{len(items) - 3} more")
    return ", ".join(labels)
