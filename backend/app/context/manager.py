from __future__ import annotations
import copy
import json
from dataclasses import dataclass
from typing import Any


@dataclass
class CompactionReport:
    before_tokens: int
    after_tokens: int
    turns_compacted: int
    summary_preview: str


class ContextManager:
    def __init__(
        self,
        max_context_tokens: int = 32_000,
        trigger_ratio: float = 0.75,
        keep_recent_groups: int = 4,
        max_tool_output_chars: int = 6_000,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.trigger_ratio = trigger_ratio
        self.keep_recent_groups = keep_recent_groups
        self.max_tool_output_chars = max_tool_output_chars

    def truncate_tool_output(self, output: str) -> tuple[str, bool]:
        """Preserve head (60%) and tail (40%) of oversized outputs."""
        if len(output) <= self.max_tool_output_chars:
            return output, False

        head_budget = int(self.max_tool_output_chars * 0.6)
        tail_budget = self.max_tool_output_chars - head_budget
        omitted_chars = len(output) - self.max_tool_output_chars
        omitted_lines = output[head_budget:-tail_budget].count("\n")

        truncated = (
            f"{output[:head_budget]}\n"
            f"... [truncated {omitted_chars} chars (~{omitted_lines} lines); "
            f"narrow your search or pass start_line/end_line to read_file] ...\n"
            f"{output[-tail_budget:]}"
        )
        return truncated, True

    def mask_stale_tool_outputs(
        self,
        messages: list[dict[str, Any]],
        keep_recent_groups: int = 5,
        min_chars: int = 1_200,
    ) -> tuple[list[dict[str, Any]], int]:
        masked_messages = copy.deepcopy(messages)
        groups = self._group_atomic_turns(masked_messages)
        cutoff = max(0, len(groups) - keep_recent_groups)
        masked_count = 0

        for group in groups[:cutoff]:
            tool_map: dict[str, dict[str, Any]] = {}
            for message in group:
                if message.get("role") == "assistant":
                    for tool_call in message.get("tool_calls", []):
                        tool_map[str(tool_call.get("id", ""))] = tool_call
            for message in group:
                if message.get("role") != "tool":
                    continue
                content = message.get("content")
                if not isinstance(content, str) or len(content) <= min_chars:
                    continue
                tool_name = str(message.get("name") or "tool")
                tool_call = tool_map.get(str(message.get("tool_call_id", "")), {})
                arguments = tool_call.get("arguments", {})
                details: list[str] = []
                first_line = content.splitlines()[0][:80] if content else ""
                if first_line.startswith("[exit="):
                    details.append(first_line)
                if isinstance(arguments, dict):
                    for key in ("path", "command", "query"):
                        if key in arguments:
                            value = str(arguments[key]).replace("\n", " ")[:160]
                            details.append(f"{key}={value!r}")
                detail_text = f"; {', '.join(details)}" if details else ""
                message["content"] = (
                    f"[Earlier {tool_name} output omitted ({len(content)} chars{detail_text}); "
                    "re-run or re-read if needed]"
                )
                masked_count += 1

        return [message for group in groups for message in group], masked_count

    @staticmethod
    def estimate_tokens(
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        # Fast, deterministic ~4 chars/token approximation (plus small per-message framing overhead)
        chars = len(system_prompt)
        if tools:
            chars += len(json.dumps(tools, separators=(",", ":")))
        for msg in messages:
            chars += len(json.dumps(msg, separators=(",", ":"))) + 16
        return max(1, chars // 4)

    @staticmethod
    def _group_atomic_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        """Group messages so assistant tool_calls and their tool results are never split."""
        groups: list[list[dict[str, Any]]] = []
        i = 0
        while i < len(messages):
            msg = messages[i]
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                group = [msg]
                i += 1
                while i < len(messages) and messages[i].get("role") == "tool":
                    group.append(messages[i])
                    i += 1
                groups.append(group)
            else:
                groups.append([msg])
                i += 1
        return groups

    @staticmethod
    def _summarize_groups(groups: list[list[dict[str, Any]]], prior_summary: str | None = None) -> str:
        """Zero-cost deterministic summary of compacted turns (files, edits, commands, errors)."""
        files_touched: list[str] = []
        commands_run: list[str] = []
        errors: list[str] = []

        for group in groups:
            tool_map: dict[str, tuple[str, dict[str, Any]]] = {}
            for msg in group:
                if msg.get("role") == "assistant":
                    for tc in msg.get("tool_calls", []):
                        name = tc.get("name", "")
                        args = tc.get("arguments", {})
                        tool_map[tc.get("id", "")] = (name, args)
                        if name in ("read_file", "edit_file", "write_file") and "path" in args:
                            entry = f"{name}({args['path']})"
                            if entry not in files_touched:
                                files_touched.append(entry)
                        elif name == "run_command" and "command" in args:
                            commands_run.append(str(args["command"])[:120])
                elif msg.get("role") == "tool":
                    content = str(msg.get("content", ""))
                    t_name, _ = tool_map.get(msg.get("tool_call_id", ""), (msg.get("name", "tool"), {}))
                    first_line = content.splitlines()[0][:160] if content else ""
                    if "[exit=0" not in content and (
                        "error" in content.lower()
                        or "failed" in content.lower()
                        or "[exit=" in content
                        or "timed out" in content.lower()
                    ):
                        errors.append(f"{t_name}: {first_line}")

        parts: list[str] = ["[COMPACTED EARLIER HISTORY]"]
        if prior_summary:
            # Retain previous summary lines cleanly without unbounded growth
            prev_lines = [ln for ln in prior_summary.splitlines() if ln and not ln.startswith("[COMPACTED")]
            parts.extend(prev_lines[-6:])
        if files_touched:
            parts.append("Files accessed/modified: " + ", ".join(files_touched[-12:]))
        if commands_run:
            parts.append("Commands run: " + " | ".join(commands_run[-8:]))
        if errors:
            parts.append("Notable errors/failures: " + " ; ".join(errors[-5:]))
        parts.append("Full raw trace is preserved in SQLite. Continue solving the original task.")
        return "\n".join(parts)

    def maybe_compact(
        self,
        messages: list[dict[str, Any]],
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[list[dict[str, Any]], CompactionReport | None]:
        before_tokens = self.estimate_tokens(messages, system_prompt, tools)
        threshold = int(self.max_context_tokens * self.trigger_ratio)
        if before_tokens <= threshold or len(messages) <= 2:
            return messages, None

        # Always keep message[0] (the original task prompt)
        task_msg = messages[0]
        rest = messages[1:]

        prior_summary: str | None = None
        if rest and rest[0].get("role") == "user" and str(rest[0].get("content", "")).startswith("[COMPACTED"):
            prior_summary = str(rest[0]["content"])
            rest = rest[1:]

        groups = self._group_atomic_turns(rest)
        if len(groups) <= 1:
            return messages, None

        # Keep up to keep_recent_groups, reducing down to 1 if even recent groups exceed budget
        keep_n = min(self.keep_recent_groups, max(1, len(groups) - 1))
        while keep_n >= 1:
            evicted = groups[:-keep_n]
            kept = groups[-keep_n:]
            summary_text = self._summarize_groups(evicted, prior_summary=prior_summary)
            candidate = [task_msg, {"role": "user", "content": summary_text}]
            for g in kept:
                candidate.extend(g)
            after_tokens = self.estimate_tokens(candidate, system_prompt, tools)
            if after_tokens <= threshold or keep_n == 1:
                report = CompactionReport(
                    before_tokens=before_tokens,
                    after_tokens=after_tokens,
                    turns_compacted=len(evicted),
                    summary_preview=summary_text[:300],
                )
                return candidate, report
            keep_n -= 1

        return messages, None
