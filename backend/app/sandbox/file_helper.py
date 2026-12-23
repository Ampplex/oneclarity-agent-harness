from __future__ import annotations

FILE_HELPER_PY = r"""
import base64, json, os, sys
from pathlib import Path

req = json.loads(base64.b64decode(sys.argv[1]).decode("utf-8"))
root = Path(req["root"]).resolve()
op = req["op"]

def safe_path(rel: str) -> Path:
    if os.path.isabs(rel):
        raise ValueError(f"Absolute paths are not allowed: {rel}")
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Path '{rel}' escapes workspace root.")
    return target

try:
    if op == "read":
        p = safe_path(req["path"])
        if not p.is_file():
            print(json.dumps({"ok": False, "output": f"File not found: {req['path']}"}))
            sys.exit(0)
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(req.get("start_line", 1))) - 1
        end = req.get("end_line")
        end_idx = len(lines) if end is None else int(end)
        numbered = [f"{i + 1}: {line}" for i, line in enumerate(lines[start:end_idx], start=start)]
        print(json.dumps({"ok": True, "output": "\n".join(numbered)}))

    elif op == "write":
        p = safe_path(req["path"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(req["content"], encoding="utf-8")
        print(json.dumps({"ok": True, "output": f"Wrote {len(req['content'])} bytes to {req['path']}"}))

    elif op == "edit":
        p = safe_path(req["path"])
        if not p.is_file():
            print(json.dumps({"ok": False, "output": f"File not found: {req['path']}"}))
            sys.exit(0)
        text = p.read_text(encoding="utf-8")
        old_s, new_s = req["old_str"], req["new_str"]
        count = text.count(old_s)
        if count == 0:
            print(json.dumps({"ok": False, "output": f"old_str not found in {req['path']}."}))
        elif count > 1:
            print(json.dumps({"ok": False, "output": f"old_str matched {count} times in {req['path']}; provide more context."}))
        else:
            p.write_text(text.replace(old_s, new_s, 1), encoding="utf-8")
            print(json.dumps({"ok": True, "output": f"Edited {req['path']} successfully."}))

    else:
        print(json.dumps({"ok": False, "output": f"Unknown op: {op}"}))
except Exception as e:
    print(json.dumps({"ok": False, "output": str(e)}))
"""
