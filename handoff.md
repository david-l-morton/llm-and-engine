# Handoff — 2026-06-26

Branch `feat/gguf-quant-bench`, HEAD ~`811e0862` (two thin-harness commits after `2be540f5`).
Intended next: try Gemma native tool schema BEFORE retraining.

---

## 1. Critical finding — we fought Gemma's native schema

Gemma 4 E4B ships with baked-in special tokens for tool calling and thinking:

| Token | Purpose |
|---|---|
| `<\|tool>` / `<tool\|>` | Tool declarations block delimiter |
| `<\|tool_call>` / `<tool_call\|>` | Model emits a call: `call:name{arg:<\|"\|>val<\|"\|>}` |
| `<\|tool_response>` / `<tool_response\|>` | Tool response: `response:name{field:val}` |
| `<\|think\|>` | Thinking block |

These are single special tokens (ids 46–51, 98–106). Our custom tags — `<tool>`, `</tool>`, `<skill>`, `</skill>`, `<think>`, `</think>`, `<tool_result>`, `</tool_result>`, `<goal>`, `</goal>` — are NOT in the tokenizer. Each is 2–3 subword tokens.

Official docs show native output:
```
<|tool_call|>call:get_current_weather{location:<|"|>Tokyo, JP<|"|>}<tool_call|>
<|tool_response|>response:get_current_weather{temperature:15,weather:<|"|>sunny<|"|>}<tool_response|>
```

Thinking uses `AutoProcessor.apply_chat_template(..., tools=tools, enable_thinking=True)` and `processor.parse_response(output)`, yielding structured `tool_calls`, `thinking`, `content` fields — not our literal `<think>...</think>`.

**What we did instead:**
- Trained `<skill>/<tool>` XML, not native delimiters
- Up-weighted format tags at 8× (`data_pipeline.py:18`) to "beat the base prior"
- Stripped native tokens like `<tool_call|>` as artifacts (`inference.py:564-572`)
- Remapped `role="tool"` to `<tool_result>`-wrapped user text (`chat_format.py`) because Gemma's template drops `role="tool"` — rather than using native `<tool_response>`
- Used `AutoTokenizer` not `AutoProcessor`, never passing `tools=` or `enable_thinking=`

**Training did work** — v4 learned our invented XML protocol (routing verb 88.7%, tool F1 0.81). But it fought the model's pretrained schema at every step.

---

## 2. Benchmark / routing status (frozen v4)

From `chart_data.py` and `docs/report/README.md` (2026-06-24 Kaggle run):

| metric | v4 adapter | base | notes |
|---|---|---|---|
| Routing verb accuracy | 88.7% | 49.6% | native (fair) 3-class, n=142 |
| Tool F1 | 0.81 | 0.42 | adapter recalibrated the over-firer |
| Skill F1 | 0.94 | 0.56 | |
| OOD STRESS completion | 91.7% | — | cooking/music/wellness/tax, n=60 |
| OOD grounded | 95% | — | strongest result |

Training loss: start ~10.8, end ~0.54, min=0.33 at update 213/250. Loss curve is healthy.

Known artifacts (NOT weight problems):
- Chess completion 13.5% → harness artifact (board hook made `board_state` redundant). Fixed; not yet re-run at parity.
- Slices G/H name-slips → `skill:threats` instead of `skill:chess-coach`. Verb correct, harness recovers. Eval artifact from forced fast-mode on auto-trained slices.
- The 98.5% confusion run is misleading (all-skill val, not 3-class).

---

## 3. Answer quality findings (serve + corpus)

Corpus analysis of 72,329 train rows:

- **70.2%** of finals end with a question / offer-closer
- Chess analysis slices: **100%** offer-closer monoculture
- **V1_N_human_chat_skill_bridge**: 71.5% process-narration ("I used the helper / loaded chess-coach...") instead of answering

This matches the live "feels like deflection / not useful final answer" complaint.

Documented in `docs/findings/2026-06-25-answer-quality-serve-fixes-and-corpus-finding.md`:
- Serve fixes landed (#1 move coercion, #2 degenerate-final guard, #3 result-echo strip)
- Corpus finding scopes a targeted v5 retrain (rewrite V1_N, break closer monoculture)
- Recommends ONE clean rerun first, THEN decide v5 based on answer quality

---

## 4. Recent harness patches (all on `feat/gguf-quant-bench`, both pushed)

`46c1b714 fix(serve): keep board grounding in thin mode`
- `CHESS_THIN_HARNESS=1` still drops broad rescue (eval/best_move force-route)
- But keeps minimal board grounding: `board_state`, `legal_moves`, `threats`
- With `CHESS_BOARD_HOOK=0`, board-dependent questions run fact tools not pure prose
- Tests: `test_thin_harness.py` + `test_web_app.py`

`811e0862 test(serve): cover thin board grounding at app layer`
- App-level regression: thin harness + board hook off + board-dependent safety question → still fires `board_state` + `threats`

Earlier (same branch, still in log):
- `2be540f5` ground board-off explanations (board_state fields=all, puzzle setup context)
- `05d1e884` accept mate SAN positional moves (Qh4# coercion)
- `58344fe7` harden goal and puzzle loop

Full backend: **295 passed**, 2 warnings.

---

## 5. Previous answer about retrain

From our conversation chain, the progressive answer was:
1. First answer: "don't retrain — harness/config fixes are enough, unless live answer quality still shows deflection."
2. Second answer: "our harness is not close enough to Claude/OpenAI structured tool semantics."
3. Third answer (corrected): **"Gemma 4 has its own native tool/thinking schema. We didn't know it, so we trained custom XML against it."**

---

## 6. Recommendation — try native schema first, then decide

**Do not retrain yet.** Instead, probe the base model's native format:

Run on Kaggle/Colab:
```python
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained("google/gemma-4-E4B-it-qat-q4_0-unquantized")

tools = [{"type": "function", "function": {"name": "board_state", ...}}]

messages = [
    {"role": "system", "content": "You are a chess coach."},
    {"role": "user", "content": "is my queen safe on a5?"},
]

# Native format with thinking
text = processor.apply_chat_template(messages, tools=tools, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=True)
# Render with skip_special_tokens=False to see exact native tokens:
print(text)

# Generate one call
inputs = processor(text=text, return_tensors="pt").to(device)
out = model.generate(**inputs, max_new_tokens=256)
raw = processor.decode(out[0][input_len:], skip_special_tokens=False)

# Parse structured output (should handle tool_calls, thinking, content)
result = processor.parse_response(raw)
print(result.get("tool_calls"))
print(result.get("thinking"))
print(result.get("content"))
```

**What this answers:**
1. Does the native `apply_chat_template(tools=..., enable_thinking=True)` prompt produce sensible tool calls out of the box without fine-tuning?
2. Does `processor.parse_response()` correctly separate thinking / tool_calls / final text?
3. What does the rendered prompt actually look like (exact token-level shape)?

If native schema works out of the box → we can build v5 data around that format, using `AutoProcessor` for both train and serve. No more XML, no more `FORMAT_WEIGHT=8.0` hack.

If native schema works reasonably but needs SFT polish → v5 retrain with the same native format, just better answer quality data.

If native schema doesn't work at all → we may need to stick with a custom harness, but we should measure the delta explicitly instead of assuming.

---

## 7. Key files to know

| File | Role |
|---|---|
| `src/llm/llm_training/system_prompt.py` | Contract text (our XML `BASE_HARNESS`) |
| `src/llm/backend/inference.py` | CoachLoop: marshal calls, rescue layer, thin gate |
| `src/llm/backend/toolfmt.py` | Parse `<tool>name arg=value</tool>` |
| `src/llm/backend/tools.py` | ToolExecutor, validation, dispatch |
| `src/llm/llm_training/data_pipeline.py` | Tokenization, FORMAT_WEIGHT, remap |
| `src/llm/llm_training/chat_format.py` | `remap_tool_messages` (tool→user text) |
| `src/llm/llm_training/report/chart_data.py` | Benchmark numbers + version history |
| `src/llm/backend/model_hf.py` | HF serve path, `apply_chat_template` |
| `src/llm/backend/model_gguf.py` | GGUF serve path, `create_chat_completion` |
| `src/llm/llm_training/train_unsloth.py` | Actual training loop |
| `docs/report/README.md` | Presentation reading guide, gap list |
| `docs/findings/2026-06-25-answer-quality-serve-fixes-and-corpus-finding.md` | Corpus finding that scopes v5 |
| `docs/findings/2026-06-25-train-serve-parity-audit.md` | Board hook artifact (13.5%) |
| `docs/findings/2026-06-24-harness-live-vs-benchmark-gap.md` | Three different prompts |
| `results/gemma4_chess_e4b_kaggle/tokenizer_config.json` | Native special tokens evidence |

---

## 8. Colab / serve

- Colab link: `https://colab.research.google.com/github/david-l-morton/llm-and-engine/blob/feat/gguf-quant-bench/src/llm/llm_training/colab_serve_e4b.ipynb`
- Latest pushed HEAD: `811e0862`
- Cell 3 must reset to `FETCH_HEAD`, not a hardcoded branch ref
- Backend tests: `PYTHONPATH=src/llm python -m pytest src/llm/backend -q` → **295 passed**

---

## 9. Decision flow

```
Native probe works out of box
  └─> Build v5 protocol around native format
      └─> Retrain with answer-quality fixes + native format
          └─> No more XML, no more FORMAT_WEIGHT hack

Native probe needs SFT but format is right
  └─> v5 retrain: native format + answer-quality data fixes

Native probe fails
  └─> Fall back: continue XML protocol, but now we have measured evidence
      └─> v5 retrain: XML protocol + answer-quality data fixes
```
