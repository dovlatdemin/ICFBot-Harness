"""Write only fixed event labels, counts and flags to the audit trail."""

import json
from pathlib import Path
from threading import Lock


_WRITE_LOCK = Lock()
DEFAULT_TRACE = Path(__file__).with_name("results") / "trace.jsonl"


def write_step(path, history, *, run_id, step, tool, arguments, status, result_count, reason,
               diagnostic=None):
    row = {
        "run_id": run_id,
        "step": step,
        "tool": tool,
        "arguments": arguments,
        "result": {"status": status, "items": result_count},
        "stop_reason": reason,
    }
    if diagnostic is not None:
        row["result"]["diagnostic"] = diagnostic
    if path is not None:
        path = Path(path)
        with _WRITE_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    history.append(row)
