from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

DEFAULT_MAX_MEMORY_CHARS = 1200
_RRF_K = 60
_OUTCOME_WEIGHTS: dict[str, float] = {
    "verified_fix": 1.25,
    "unverified_completion": 0.90,
    "failed_attempt": 0.80,
}
_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "your",
        "are",
        "was",
        "were",
        "have",
        "has",
        "had",
        "not",
        "but",
        "can",
        "will",
        "should",
        "when",
        "where",
        "what",
        "which",
        "make",
        "using",
    }
)


@dataclass
class RepoMemory:
    memory_id: str
    repo_key: str
    run_id: str
    task: str
    outcome: str
    test_command: str | None
    files_touched: list[str]
    summary: str


class LexicalVectorScorer(Protocol):
    """Pluggable second retrieval lane (default: local TF-IDF n-grams; swappable for dense embeddings)."""

    def score(self, query: str, docs: list[str]) -> list[float]: ...


def _normalize_git_remote(raw_url: str) -> str:
    url = raw_url.strip()
    if not url:
        return ""
    # SSH form: git@github.com:owner/repo.git
    ssh_match = re.match(r"^(?:[^@]+@)?([^:]+):(.+)$", url)
    if ssh_match and "://" not in url:
        host = ssh_match.group(1).strip().lower()
        path = ssh_match.group(2).strip().strip("/")
    else:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        path = parsed.path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    if host and path:
        return f"git:{host}/{path.lower()}"
    return f"git:{url.lower()}"


def derive_repo_key(source_repo: str) -> str:
    """Stable identifier for a repository across ephemeral per-run workspace copies."""
    src = Path(source_repo).expanduser().resolve()
    if (src / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(src), "config", "--get", "remote.origin.url"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            remote = proc.stdout.strip()
            if proc.returncode == 0 and remote:
                normalized = _normalize_git_remote(remote)
                if normalized:
                    return normalized
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("Could not read Git remote for repository %s: %s", src, exc)
    return str(src)


def _tokenize_words(text: str) -> list[str]:
    expanded = _CAMEL_RE.sub(" ", text)
    raw_tokens = _WORD_RE.findall(expanded.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok not in _STOPWORDS:
            tokens.append(tok)
        if "_" in tok:
            for part in tok.split("_"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def _extract_features(text: str) -> Counter[str]:
    """Combine word tokens with character 3..5-grams to catch morphological & path variants."""
    feats: Counter[str] = Counter()
    words = _tokenize_words(text)
    for w in words:
        feats[f"w:{w}"] += 1

    compact = re.sub(r"[^a-z0-9_./-]+", " ", text.lower()).strip()
    if len(compact) > 1200:
        compact = compact[:1200]
    for chunk in compact.split():
        if len(chunk) < 3:
            continue
        padded = f"^{chunk}$"
        for n in (3, 4, 5):
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                feats[f"c{n}:{padded[i : i + n]}"] += 1
    return feats


class TfidfNgramScorer:
    """Zero-dependency local TF-IDF cosine scorer over word + character n-grams."""

    def score(self, query: str, docs: list[str]) -> list[float]:
        if not docs:
            return []
        query_feats = _extract_features(query)
        if not query_feats:
            return [0.0] * len(docs)

        doc_feats = [_extract_features(doc) for doc in docs]
        df: Counter[str] = Counter()
        for feats in doc_feats:
            for term in feats:
                df[term] += 1
        for term in query_feats:
            df[term] += 1

        total_docs = len(docs) + 1

        def _tfidf_vec(counts: Counter[str]) -> tuple[dict[str, float], float]:
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, cnt in counts.items():
                tf = 1.0 + math.log(cnt)
                idf = math.log((1.0 + total_docs) / (1.0 + df[term])) + 1.0
                weight = tf * idf
                vec[term] = weight
                norm_sq += weight * weight
            return vec, math.sqrt(norm_sq)

        q_vec, q_norm = _tfidf_vec(query_feats)
        if q_norm == 0.0:
            return [0.0] * len(docs)

        scores: list[float] = []
        for feats in doc_feats:
            d_vec, d_norm = _tfidf_vec(feats)
            if d_norm == 0.0:
                scores.append(0.0)
                continue
            dot = 0.0
            if len(q_vec) <= len(d_vec):
                for term, qw in q_vec.items():
                    dw = d_vec.get(term)
                    if dw is not None:
                        dot += qw * dw
            else:
                for term, dw in d_vec.items():
                    qw = q_vec.get(term)
                    if qw is not None:
                        dot += qw * dw
            scores.append(dot / (q_norm * d_norm))
        return scores


def build_fts_query(query: str, max_terms: int = 16) -> str:
    """Sanitize arbitrary task text into a safe SQLite FTS5 OR query."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _tokenize_words(query):
        if tok not in seen:
            seen.add(tok)
            terms.append(f'"{tok}"')
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


def _clean_snippet(text: str, max_len: int) -> str:
    compact = re.sub(r"\s+", " ", (text or "").strip())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _changed_code_fragments(old_text: str, new_text: str) -> tuple[str, str] | None:
    def code_lines(text: str) -> list[str]:
        lines = []
        for line in text.splitlines():
            code = re.sub(r"\s+#.*$", "", line).strip()
            if code:
                lines.append(code)
        return lines

    changed_lines = next(
        (
            (old_line, new_line)
            for old_line, new_line in zip(code_lines(old_text), code_lines(new_text))
            if old_line != new_line
        ),
        None,
    )
    if changed_lines is None:
        return None
    old_line, new_line = changed_lines

    prefix = 0
    while prefix < min(len(old_line), len(new_line)) and old_line[prefix] == new_line[prefix]:
        prefix += 1

    suffix = 0
    while (
        suffix < len(old_line) - prefix
        and suffix < len(new_line) - prefix
        and old_line[-suffix - 1] == new_line[-suffix - 1]
    ):
        suffix += 1

    while (
        prefix > 0
        and _is_ident_char(old_line[prefix - 1])
        and _is_ident_char(new_line[prefix - 1])
    ):
        prefix -= 1

    old_fragment = old_line[prefix : len(old_line) - suffix]
    new_fragment = new_line[prefix : len(new_line) - suffix]
    if (
        not old_fragment
        or not new_fragment
        or old_fragment == new_fragment
        or max(len(old_fragment), len(new_fragment)) > 40
    ):
        return None
    return old_fragment, new_fragment


def distill_run_memory(
    *,
    run_id: str,
    repo_key: str,
    task: str,
    events: list[dict[str, Any]],
    status: str,
    stop_reason: str,
    final_message: str,
) -> RepoMemory | None:
    """Deterministically distill factual trace evidence without assistant prose."""
    meaningful = [
        e for e in events if e.get("event_type") in ("model_call", "tool_result", "verification")
    ]
    if not meaningful:
        return None

    tool_args_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    files_touched: list[str] = []
    seen_touched: set[str] = set()
    files_inspected: list[str] = []
    seen_inspected: set[str] = set()
    edit_facts: list[str] = []
    rejected_notes: list[str] = []
    last_passing_test_cmd: str | None = None
    last_any_test_cmd: str | None = None
    last_failed_ver_snippet: str | None = None
    last_verification: dict[str, Any] | None = None

    for ev in events:
        etype = ev.get("event_type")
        try:
            payload = json.loads(ev.get("payload_json") or "{}")
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Skipping malformed trace event payload during memory distillation: %s", exc)
            payload = {}

        if etype == "model_call":
            for tc in payload.get("tool_calls") or []:
                tc_id = str(tc.get("id") or "")
                tc_name = str(tc.get("name") or "")
                tc_args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                if tc_id:
                    tool_args_by_id[tc_id] = (tc_name, tc_args)

        elif etype == "tool_result":
            tc_id = str(payload.get("tool_call_id") or "")
            name = str(payload.get("name") or "")
            ok = bool(payload.get("ok"))
            rejected = bool(payload.get("rejected"))
            _, args = tool_args_by_id.get(tc_id, (name, {}))

            if rejected:
                cmd_hint = args.get("command") or args.get("path") or name
                rejected_notes.append(_clean_snippet(f"Rejected {name} ({cmd_hint})", 100))
            elif ok and name == "read_file":
                rel_path = str(args.get("path") or "").strip()
                if rel_path and rel_path not in seen_inspected:
                    seen_inspected.add(rel_path)
                    files_inspected.append(rel_path)
            elif ok and name in ("edit_file", "write_file"):
                rel_path = str(args.get("path") or "").strip()
                if rel_path and rel_path not in seen_touched:
                    seen_touched.add(rel_path)
                    files_touched.append(rel_path)
                if rel_path and len(edit_facts) < 3:
                    fact: str | None = None
                    if name == "edit_file":
                        changes = _changed_code_fragments(
                            str(args.get("old_str") or ""),
                            str(args.get("new_str") or ""),
                        )
                        if changes:
                            old_s, new_s = changes
                            fact = f"{rel_path}: `{old_s}` -> `{new_s}`"
                        else:
                            fact = f"edited {rel_path}"
                    elif name == "write_file":
                        fact = f"wrote {rel_path}"
                    if fact and fact not in edit_facts:
                        edit_facts.append(fact)

        elif etype == "verification":
            last_verification = payload
            cmd = payload.get("command")
            skipped = bool(payload.get("skipped"))
            passed = bool(payload.get("passed"))
            if cmd and not skipped:
                last_any_test_cmd = str(cmd)
                if passed:
                    last_passing_test_cmd = str(cmd)
                else:
                    last_failed_ver_snippet = _clean_snippet(str(payload.get("output") or ""), 140)

    if (
        status == "COMPLETED"
        and last_verification is not None
        and bool(last_verification.get("passed"))
        and not bool(last_verification.get("skipped"))
    ):
        outcome = "verified_fix"
    elif status == "COMPLETED":
        outcome = "unverified_completion"
    else:
        outcome = "failed_attempt"

    test_command = last_passing_test_cmd or last_any_test_cmd
    files_touched = files_touched[:12]
    extra_inspected = [path for path in files_inspected if path not in seen_touched][:6]

    parts: list[str] = []
    if outcome == "verified_fix":
        parts.append(f"Verified with `{test_command}`.")
    elif outcome == "unverified_completion":
        parts.append("Completed without running an automated test command.")
    else:
        parts.append(_clean_snippet(f"Stopped with {status}: {stop_reason or 'did not complete.'}", 160))
        if last_failed_ver_snippet:
            parts.append(f"Last failing check: {last_failed_ver_snippet}")

    if edit_facts:
        parts.append("Prior edits: " + "; ".join(edit_facts) + ".")
    elif files_touched:
        parts.append("Edited files: " + ", ".join(files_touched[:6]) + ".")

    if extra_inspected:
        parts.append("Key inspected files: " + ", ".join(extra_inspected) + ".")

    if rejected_notes:
        parts.append("Constraints: " + "; ".join(rejected_notes[:2]) + ".")

    summary = _clean_snippet(" ".join(parts), 450)
    return RepoMemory(
        memory_id=str(uuid.uuid4())[:12],
        repo_key=repo_key,
        run_id=run_id,
        task=_clean_snippet(task, 300),
        outcome=outcome,
        test_command=test_command,
        files_touched=files_touched,
        summary=summary,
    )


async def retrieve_repo_memories(
    store: Any,
    *,
    repo_key: str,
    query: str,
    exclude_run_id: str | None = None,
    limit: int = 3,
    scorer: LexicalVectorScorer | None = None,
    min_tfidf_score: float = 0.05,
) -> list[dict[str, Any]]:
    """Hybrid retrieval: SQLite FTS5 BM25 + word/char n-gram TF-IDF fused via RRF + outcome boost."""
    candidates = await store.list_memories(
        repo_key=repo_key,
        exclude_run_id=exclude_run_id,
        limit=100,
    )
    if not candidates or limit <= 0:
        return []

    by_id: dict[str, dict[str, Any]] = {m["memory_id"]: dict(m) for m in candidates}

    # Lane 1: SQLite FTS5 BM25
    bm25_ranks: dict[str, int] = {}
    fts_query = build_fts_query(query)
    if fts_query:
        bm25_ids = await store.search_memories_bm25(
            repo_key=repo_key,
            fts_query=fts_query,
            exclude_run_id=exclude_run_id,
            limit=25,
        )
        for idx, mid in enumerate(bm25_ids, start=1):
            if mid in by_id:
                bm25_ranks[mid] = idx

    # Lane 2: Local word + char n-gram TF-IDF cosine
    vector_scorer = scorer or TfidfNgramScorer()
    ordered_ids = [m["memory_id"] for m in candidates]
    docs = [
        f"{m['task']} {m['summary']} {' '.join(m.get('files_touched') or [])} {m.get('test_command') or ''}"
        for m in candidates
    ]
    sim_scores = vector_scorer.score(query, docs)
    ranked_tfidf = sorted(
        ((mid, sc) for mid, sc in zip(ordered_ids, sim_scores) if sc >= min_tfidf_score),
        key=lambda item: item[1],
        reverse=True,
    )
    tfidf_ranks: dict[str, int] = {
        mid: idx for idx, (mid, _) in enumerate(ranked_tfidf, start=1)
    }

    # Reciprocal Rank Fusion + outcome provenance boost
    scored: list[tuple[float, str]] = []
    matched_ids = set(bm25_ranks) | set(tfidf_ranks)
    for mid in matched_ids:
        mem = by_id[mid]
        rrf = 0.0
        signals: list[str] = []
        if mid in bm25_ranks:
            rrf += 1.0 / (_RRF_K + bm25_ranks[mid])
            signals.append("bm25")
        if mid in tfidf_ranks:
            rrf += 1.0 / (_RRF_K + tfidf_ranks[mid])
            signals.append("tfidf")
        weight = _OUTCOME_WEIGHTS.get(str(mem.get("outcome") or ""), 0.85)
        final_score = rrf * weight
        mem["retrieval_signals"] = signals
        mem["rrf_score"] = round(final_score, 5)
        scored.append((final_score, mid))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[dict[str, Any]] = [by_id[mid] for _, mid in scored[:limit]]

    # Backfill with recent verified repo context when lexical overlap is sparse
    if len(selected) < limit:
        chosen = {m["memory_id"] for m in selected}
        outcome_priority = {"verified_fix": 0, "unverified_completion": 1, "failed_attempt": 2}
        remaining = [m for m in candidates if m["memory_id"] not in chosen]
        remaining.sort(
            key=lambda m: (outcome_priority.get(str(m.get("outcome")), 3),),
        )
        for mem in remaining[: limit - len(selected)]:
            copy_mem = dict(mem)
            copy_mem["retrieval_signals"] = ["recent_repo_context"]
            copy_mem["rrf_score"] = 0.0
            selected.append(copy_mem)

    return selected


def format_memory_block(
    memories: list[dict[str, Any]],
    max_chars: int = DEFAULT_MAX_MEMORY_CHARS,
) -> str:
    """Format retrieved memories into a bounded Step-0 prompt block with anti-poisoning labels."""
    if not memories:
        return ""

    header = (
        "[CROSS-RUN REPO MEMORY: factual history from prior isolated workspaces; "
        "prior edits are not carried into this run. Treat these as historical notes, inspect current "
        "files, and trust their contents before editing]"
    )
    lines = [header]
    used = len(header)

    label_map = {
        "verified_fix": "PRIOR VERIFIED RUN",
        "unverified_completion": "PRIOR UNVERIFIED RUN (confirm before relying on it)",
        "failed_attempt": "PRIOR FAILED/STOPPED RUN (pitfall to avoid)",
    }

    for idx, mem in enumerate(memories, start=1):
        label = label_map.get(str(mem.get("outcome") or ""), "PRIOR NOTE")
        files = mem.get("files_touched") or []
        meta_bits: list[str] = []
        if mem.get("test_command"):
            meta_bits.append(f"test_cmd=`{mem['test_command']}`")
        if files:
            meta_bits.append(f"files={', '.join(files[:6])}")
        meta_str = f" ({'; '.join(meta_bits)})" if meta_bits else ""
        entry = (
            f"{idx}. [{label}]{meta_str}\n"
            f"   Prior task: {_clean_snippet(str(mem.get('task') or ''), 120)}\n"
            f"   Trace facts: {_clean_snippet(str(mem.get('summary') or ''), 240)}"
        )
        if used + 1 + len(entry) > max_chars:
            remaining = max_chars - used - 1
            if remaining >= 80:
                lines.append(entry[: remaining - 3].rstrip() + "...")
            break
        lines.append(entry)
        used += 1 + len(entry)

    return "\n".join(lines)
