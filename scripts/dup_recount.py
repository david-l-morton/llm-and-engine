"""Honest duplicate recount: hash the FULL rendered training text (system+body),
not just messages. Rows with identical messages but different skills/tool manifests
render DIFFERENT system prompts -> distinct training examples, not dups."""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path("src/llm").resolve()))
from llm_training.chat_format import remap_tool_messages  # noqa: E402
from llm_training.system_prompt import build_system  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

TRAIN = Path("data/sft/v1_2_train.jsonl.gz")
tok = AutoTokenizer.from_pretrained("src/llm/models/gemma4_e2b", trust_remote_code=True)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def rendered(row):
    system = build_system(row.get("skills_index", []), row.get("tool_manifest", []),
                          row.get("plugin_context", {}), reasoning_mode=row.get("reasoning_mode", ""))
    body = [m for m in row.get("messages", []) if m.get("role") != "system"]
    msgs = remap_tool_messages([{"role": "system", "content": system}, *body])
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except Exception:
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)


rows = list(read_rows(TRAIN))
h2slice = {}
counts = Counter()
slice_dup = Counter()
for i, row in enumerate(rows):
    h = hashlib.sha1(rendered(row).encode("utf-8")).hexdigest()
    counts[h] += 1
    h2slice[h] = row.get("slice")
    if (i + 1) % 10000 == 0:
        print(f"  rendered {i+1}/{len(rows)}", flush=True)

dup_groups = {h: c for h, c in counts.items() if c > 1}
dup_rows = sum(c - 1 for c in dup_groups.values())
for h, c in dup_groups.items():
    slice_dup[h2slice[h]] += c - 1

out = {
    "train": len(rows),
    "true_rendered_dups": dup_rows,
    "dup_groups": len(dup_groups),
    "worst_group_sizes": sorted(dup_groups.values(), reverse=True)[:8],
    "dup_rows_by_slice": dict(sorted(slice_dup.items(), key=lambda kv: -kv[1])),
}
Path("scripts/_dup_out.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps(out, indent=2))
