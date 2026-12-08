# Fine-tuning the advisor (distillation)

Goal: a small, fast open model (student) that behaves like the good advisor
(interviews, one question at a time, never proposes), so we can drop most of the
prompt and stop leaning on the code guard.

Method: **distillation**. A strong TEACHER (GPT-4o) produces ideal advisor turns
using the *real production prompt and tools*; we filter them; a small STUDENT
(Qwen 14B, decided after the pilot) trains to imitate. Training runs on
aiscalar's A100 (free); only data generation spends teacher tokens, once.

The data is generated THROUGH THE REAL APP, so every training INPUT is
byte-identical to the prompt the deployed advisor will see — no reimplementation
that can drift.

---

## Pieces (already built)
- `web_app.py` → `_distill_dump()`: when `DISTILL_DUMP=<path>` is set, appends one
  record per advisor turn: `{"input": messages sent, "completion": assistant
  turns + tool calls + tool results, "tools": schema}`. Off otherwise.
- `evals/conversations.py`: the driver. Logs in, creates projects, and drives
  scripted + persona-driven professor↔advisor conversations via the real API.
- `evals/distill_format.py`: filters (drops any turn that stacks questions or
  hands a candidate menu, via the shared mechanical checks) and formats to a
  portable OpenAI-messages JSONL: `{"messages": [...], "tools": [...]}`.

---

## Step 1 — generate (pilot: ~40 turns; needs your OpenAI key)

Two terminals on your laptop.

**Terminal A — the app, pointed at GPT-4o, dumping training records:**
```bash
cd ~/Documents/depaul-faculty-matcher
export OPENAI_API_KEY=sk-...            # your key; not stored anywhere
CHATBOT_MODEL="openai/gpt-4o" \
LLM_BASE_URL="https://api.openai.com/v1" \
LLM_API_KEY="$OPENAI_API_KEY" \
LITELLM_LOCAL_MODEL_COST_MAP=True \
SKIP_FACULTY_INDEX=1 \
DISTILL_DUMP="$PWD/evals/transcripts/distill_raw.jsonl" \
.venv/bin/uvicorn web_app:app --port 8040
```
Wait for `Uvicorn running on http://127.0.0.1:8040`.

**Terminal B — the driver (professor also uses your key):**
```bash
cd ~/Documents/depaul-faculty-matcher
export OPENAI_API_KEY=sk-...
JUDGE=0 PROF_TURNS=8 .venv/bin/python evals/conversations.py
```
This fills `evals/transcripts/distill_raw.jsonl` as it runs. Stop the app
(Ctrl-C in Terminal A) when the driver finishes.

> Scale-up later: add more personas/scenarios in `conversations.py` (more
> research domains = better generalization) and raise `PROF_TURNS`. Target
> ~60 scenarios → ~400–600 kept examples.

## Step 2 — filter + format
```bash
.venv/bin/python evals/distill_format.py \
  evals/transcripts/distill_raw.jsonl \
  evals/transcripts/distill_train.jsonl
```
Prints how many turns were kept vs dropped (empty / failed-check / duplicate).
`distill_train.jsonl` is the training file.

## Step 3 — train (QLoRA on aiscalar's A100)
Copy `distill_train.jsonl` up to aiscalar, then LoRA-tune the student. Use
**LLaMA-Factory** (built-in Qwen2.5 template + first-class tool/function-call
dataset support) or **Unsloth** (simplest single-GPU QLoRA, GGUF export for
Ollama). The dataset is OpenAI messages + tools; loss masked to assistant turns.
Start from `Qwen/Qwen2.5-14B-Instruct`. (Full commands to be added once we pick
the trainer — kept out here until the pilot confirms the data.)

## Step 4 — evaluate
Serve the tuned model (merge LoRA → GGUF → `ollama create`, or vLLM adapter),
point the demo at it:
```bash
QWEN_MODEL=<tuned-tag> PROF_TURNS=3 .venv/bin/python scratchpad/qwen_demo.py
```
Compare against base Qwen and the GPT-4o teacher with the judge (RUBRIC).

## Step 5 — serve
If better, point the app at the tuned model (same `CHATBOT_MODEL` /
`LLM_BASE_URL` mechanism as `docs/RUN_WITH_DEPAUL_MODEL.md`).

---

## Cost note
Only Step 1 spends teacher (GPT-4o) tokens, once. The pilot is tiny (~40 turns).
The full run is bounded (~60 scenarios). After that, the deployed student is
free per-conversation, and training on aiscalar is free.
