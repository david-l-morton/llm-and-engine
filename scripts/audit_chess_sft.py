from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from llm_training.system_prompt import SYSTEM_PROMPT

REQUIRED = {"id", "slice", "messages", "validated", "notes"}
SLICES = set("ABCDEFGHIJK")
TOOL_RE = re.compile(r"^<tool>(\w+)((?:\s+\w+=\S+)*)</tool>$")
SPEC_TARGETS = {
    "A": 630, "B": 385, "C": 280, "D": 315, "E": 350,
    "F": 315, "G": 140, "H": 210, "I": 420, "J": 280, "K": 175,
}
SLICES_NO_TOOL = {"J", "K"}
SLICES_TOOL = set("ABCDEFGHI")


def audit_file(path: Path) -> dict:
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))

    out = {
        "path": str(path), "total": len(recs),
        "missing_fields": 0, "bad_slice": 0,
        "validated_false": 0, "slice_counts": Counter(),
        "sys_prompt_matches_spec": 0, "sys_prompt_truncated": 0,
        "first_role_not_system": 0, "two_assistants_in_a_row": 0,
        "tool_without_prior_assistant": 0, "mode2_tool_call": 0,
        "bad_tool_grammar": 0, "j_or_k_has_tool": 0,
        "slice_a_to_i_no_tool": 0, "tool_counts": Counter(),
        "token_len_dist_user_assistant_chars": [],
    }

    for r in recs:
        miss = REQUIRED - set(r)
        if miss:
            out["missing_fields"] += 1
            continue
        sl = r.get("slice")
        if sl not in SLICES:
            out["bad_slice"] += 1
        out["slice_counts"][sl] += 1
        if not r.get("validated"):
            out["validated_false"] += 1
        msgs = r["messages"]
        if not msgs or msgs[0].get("role") != "system":
            out["first_role_not_system"] += 1
            continue
        sys_content = msgs[0]["content"]
        if sys_content.strip() == SYSTEM_PROMPT.strip():
            out["sys_prompt_matches_spec"] += 1
        if len(sys_content) < 500:
            out["sys_prompt_truncated"] += 1

        last_role = "system"
        has_tool = False
        rec_chars = 0
        for m in msgs[1:]:
            role = m.get("role")
            content = m.get("content", "")
            rec_chars += len(content)
            if role == "assistant" and last_role == "assistant":
                out["two_assistants_in_a_row"] += 1
            if role == "tool" and last_role != "assistant":
                out["tool_without_prior_assistant"] += 1
            if role == "assistant" and last_role == "tool" and "<tool>" in content:
                out["mode2_tool_call"] += 1
            if role == "assistant" and content.lstrip().startswith("<tool>"):
                has_tool = True
                stripped = content.strip()
                m_match = TOOL_RE.match(stripped)
                if not m_match:
                    out["bad_tool_grammar"] += 1
                else:
                    out["tool_counts"][m_match.group(1)] += 1
            last_role = role
        out["token_len_dist_user_assistant_chars"].append(rec_chars)
        if sl in SLICES_NO_TOOL and has_tool:
            out["j_or_k_has_tool"] += 1
        if sl in SLICES_TOOL and not has_tool:
            out["slice_a_to_i_no_tool"] += 1
    return out


def fmt(out: dict) -> str:
    lines = [f"\n=== {out['path']} ===", f"total: {out['total']}"]
    lines.append(f"missing_fields: {out['missing_fields']}")
    lines.append(f"bad_slice: {out['bad_slice']}")
    lines.append(f"validated=false: {out['validated_false']}")
    lines.append(f"sys_prompt_matches_spec_verbatim: {out['sys_prompt_matches_spec']}")
    lines.append(f"sys_prompt_truncated(<500 chars): {out['sys_prompt_truncated']}")
    lines.append(f"first_role_not_system: {out['first_role_not_system']}")
    lines.append(f"two_assistants_in_a_row: {out['two_assistants_in_a_row']}")
    lines.append(f"tool_without_prior_assistant: {out['tool_without_prior_assistant']}")
    lines.append(f"mode2_tool_call (CRITICAL): {out['mode2_tool_call']}")
    lines.append(f"bad_tool_grammar: {out['bad_tool_grammar']}")
    lines.append(f"j_or_k_has_tool (should be 0): {out['j_or_k_has_tool']}")
    lines.append(f"slice_A-I_missing_tool: {out['slice_a_to_i_no_tool']}")
    lines.append("--- slice distribution (actual vs spec target) ---")
    for sl in "ABCDEFGHIJK":
        actual = out["slice_counts"].get(sl, 0)
        target = SPEC_TARGETS[sl]
        delta = actual - target
        lines.append(f"  {sl}: {actual:4d} / target {target:4d}  ({delta:+d})")
    lines.append("--- tool call counts ---")
    for tool, n in out["tool_counts"].most_common():
        lines.append(f"  {tool}: {n}")
    if out["token_len_dist_user_assistant_chars"]:
        d = sorted(out["token_len_dist_user_assistant_chars"])
        n = len(d)
        lines.append(f"--- conversation length (chars, excl system) ---")
        lines.append(f"  min={d[0]} p50={d[n//2]} p90={d[int(n*0.9)]} p95={d[int(n*0.95)]} p99={d[int(n*0.99)]} max={d[-1]}")
    return "\n".join(lines)


def main() -> None:
    for p in ["data/sft/chess_assistant_v3_train.jsonl", "data/sft/chess_assistant_v3_val.jsonl"]:
        print(fmt(audit_file(Path(p))))


if __name__ == "__main__":
    main()
