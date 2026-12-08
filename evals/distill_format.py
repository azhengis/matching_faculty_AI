#!/usr/bin/env python3
"""Turn a raw distillation dump into a clean fine-tune training file.

The app, when run with DISTILL_DUMP=<path>, appends one record per advisor turn:
    {"input": [messages sent], "completion": [assistant turns + tool calls +
     tool results], "tools": [tool schema]}
Those INPUTS are byte-identical to the production prompt, so the student trains
on exactly what it will see when deployed.

This script FILTERS (drop any turn that breaks the one-question / no-menu rule,
using the same mechanical checks the evals use) and FORMATS to a portable
OpenAI-messages JSONL that LLaMA-Factory / Unsloth / axolotl can all ingest:
    {"messages": input + completion, "tools": [...]}
Loss is masked to assistant turns by the trainer config, not here.

Usage:
    python evals/distill_format.py RAW_DUMP.jsonl OUT_TRAIN.jsonl
"""
import json, sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from conversations import check_reply   # the mechanical one-question / no-menu checks


def final_spoken(completion: list) -> str:
    """The last assistant message that actually says something — the turn the
    researcher reads, and the one the quality checks apply to."""
    for m in reversed(completion):
        if m.get("role") == "assistant" and (m.get("content") or "").strip():
            return m["content"].strip()
    return ""


def main():
    if len(sys.argv) != 3:
        print(__doc__); sys.exit(2)
    raw_path, out_path = sys.argv[1], sys.argv[2]

    kept, dropped = [], {"empty": 0, "checks": 0, "dup": 0}
    seen = set()
    total = 0
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            rec = json.loads(line)
            comp = rec.get("completion") or []
            spoken = final_spoken(comp)
            if not spoken and not any(m.get("tool_calls") for m in comp):
                dropped["empty"] += 1
                continue
            # Mechanical quality gate: a turn that stacks questions or hands the
            # professor a candidate menu is exactly what we must NOT teach.
            if spoken and check_reply(spoken, is_opener=False):
                dropped["checks"] += 1
                continue
            # De-dup on (last user message, final spoken) so repeated openings
            # across scenarios don't dominate the set.
            last_user = next((m.get("content") for m in reversed(rec.get("input") or [])
                              if m.get("role") == "user"), "")
            key = (str(last_user)[:400], spoken[:400])
            if key in seen:
                dropped["dup"] += 1
                continue
            seen.add(key)
            kept.append({"messages": (rec.get("input") or []) + comp,
                         "tools": rec.get("tools") or []})

    with open(out_path, "w", encoding="utf-8") as f:
        for ex in kept:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    print(f"read {total} raw turns")
    print(f"  dropped empty:       {dropped['empty']}")
    print(f"  dropped failed-check:{dropped['checks']}")
    print(f"  dropped duplicate:   {dropped['dup']}")
    print(f"KEPT {len(kept)} training examples -> {out_path}")


if __name__ == "__main__":
    main()
