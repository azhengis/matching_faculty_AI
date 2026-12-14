# Running the website on the DePaul (Qwen) model

## The big picture (3 pieces)
- **The model** — Qwen2.5-72B — runs on **DePaul's GPU server** (`aiscalar`). Installed once; it stays there.
- **The website** — runs on **your laptop**.
- **A tunnel** — connects your laptop to the model on DePaul.

> Production note: the deployed site on Railway *cannot* reach DePaul's internal
> server yet. This runbook is for running the site **locally on your laptop**
> against the DePaul model. Public/production networking is a separate task.

## Installed once — NEVER redo
These live on DePaul's disk and survive logouts/reboots:
- Ollama (in `~/ollama` on aiscalar)
- The Qwen2.5-72B model (downloaded)

If your SSH session expires, **none of this is lost.** You only restart the
*server process* and reopen the tunnel.

---

## Each work session: 3 terminals

### Terminal 1 — the model server (on DePaul, kept alive with tmux)
```bash
ssh azhengis@aiscalar

# Is it already running? Try to attach:
tmux attach -t ollama
```
- If it attaches and you see Ollama logs → **it's already running, you're done with T1.** Detach with `Ctrl-b` then `d`.
- If it says "no server"/"no session" → start it fresh:
```bash
tmux new -s ollama
# inside tmux, paste these:
export PATH=$HOME/ollama/bin:$PATH
export CUDA_VISIBLE_DEVICES=3
export OLLAMA_HOST=127.0.0.1:11500
export OLLAMA_CONTEXT_LENGTH=32768
export OLLAMA_KEEP_ALIVE=-1        # keep the model resident in the GPU forever
ollama serve
# leave it running; detach with Ctrl-b then d
```
`OLLAMA_KEEP_ALIVE=-1` is the important one: without it Ollama unloads the model
from the GPU after ~5 min idle, and the next request is slow (or looks dead)
while it reloads. With `-1` the model stays loaded between conversations.
Quick check it's alive (from any aiscalar shell):
```bash
curl -s http://127.0.0.1:11500/v1/models
```
Should list `qwen`. If "address already in use" when starting: `pkill -u "$USER" -f ollama; sleep 3` then start again.

### Terminal 2 — the tunnel (on your LAPTOP) — keep open

Use **autossh**, which reopens the tunnel automatically whenever it drops (a
plain `ssh -N` dies on sleep/Wi-Fi blips and does not come back). One-time
install: `brew install autossh`. Then:
```bash
autossh -M 0 -N \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -o ExitOnForwardFailure=yes \
  -L 11500:127.0.0.1:11500 azhengis@aiscalar
```
No output = working. This connects laptop → DePaul model, and **reconnects on its
own** within seconds if the connection drops. Reopen it each session (it lives on
your laptop). Plain `ssh -N -L 11500:127.0.0.1:11500 azhengis@aiscalar` still
works if you do not have autossh, but it will not auto-recover.

> Even with all this, the laptop sleeping or the Wi-Fi dropping can still break
> the tunnel briefly. That is why the app has a **fallback** (below): if the
> open model is unreachable on a given turn, that turn automatically runs on the
> heavy model (Claude) instead, so the website never errors out.

### Terminal 3 — the website (on your LAPTOP) — keep open
```bash
cd ~/code/depaul-faculty-matcher
CHATBOT_MODEL="openai/qwen2.5:72b-instruct" \
LLM_BASE_URL="http://127.0.0.1:11500/v1" \
LLM_API_KEY="ollama" \
LITELLM_LOCAL_MODEL_COST_MAP=True \
.venv/bin/uvicorn web_app:app --port 8000
```
Wait for `Uvicorn running on http://127.0.0.1:8000` (and a line
`Advisor model: openai/qwen2.5:72b-instruct @ http://127.0.0.1:11500/v1`).
This window stays running — that's the server, not a hang.

### Browser
Open **http://localhost:8000** → log in → start a project → chat.
The advisor now answers using Qwen on DePaul's GPU.

---

## Hybrid: cheap/open model for the easy turns, Claude for the hard ones

The advisor can run on TWO models at once. The heavy line is **"from the
literature review on"**:
- **The interview** — specify the problem, draft the research questions → `CHATBOT_MODEL` (light/open)
- **Everything from the literature review on** — the live literature search and
  review, the problem statement, and the whole build phase (novelty, objectives,
  methodology, ...) → `CHATBOT_MODEL_HEAVY` (strong)

The switch is the research-questions field: once the interview has produced
research questions, the next work is real drafting, so the strong model takes
over. Set `CHATBOT_MODEL_HEAVY` and the app does the rest. The profile page and
all the simple turns stay on `CHATBOT_MODEL`. Leave `CHATBOT_MODEL_HEAVY` unset
and every turn uses `CHATBOT_MODEL` (single-model, unchanged).

**Example A — self-hosted Qwen for the easy turns + Claude for the hard ones**
(needs the tunnel up AND an `ANTHROPIC_API_KEY`):
```bash
cd ~/code/depaul-faculty-matcher
export ANTHROPIC_API_KEY=sk-ant-...
CHATBOT_MODEL="openai/qwen2.5:32b-instruct" \
LLM_BASE_URL="http://127.0.0.1:11500/v1" \
LLM_API_KEY="ollama" \
CHATBOT_MODEL_HEAVY="claude-sonnet-5" \
LITELLM_LOCAL_MODEL_COST_MAP=True \
.venv/bin/uvicorn web_app:app --port 8000
```

**Example B — two Claude tiers, NO self-hosting / NO tunnel needed**
(cheap Haiku for the interview, Opus for the hard drafting):
```bash
cd ~/code/depaul-faculty-matcher
export ANTHROPIC_API_KEY=sk-ant-...
CHATBOT_MODEL="claude-haiku-4-5-20251001" \
CHATBOT_MODEL_HEAVY="claude-opus-5" \
.venv/bin/uvicorn web_app:app --port 8000
```

On startup you'll see both lines:
`Advisor light model: ...` and `Advisor heavy model: ...`.

If the strong model is ALSO self-hosted (on a second server), point it there with
`LLM_BASE_URL_HEAVY` / `LLM_API_KEY_HEAVY`.

### Fallback — the website never breaks when the tunnel drops
When `CHATBOT_MODEL_HEAVY` is set, any turn that would use the open model but
**can't reach it** (tunnel down, server restarting) automatically runs on the
heavy model (Claude) instead. The user sees a normal answer; the only
difference is that turn used the vendor model. You'll see a server log line like
`light model ... unreachable (ConnectionError); falling back to claude-...`.
This is why the hybrid setup keeps working through the inevitable tunnel blips.
(It's one-directional: a real request error is NOT hidden, and we never
downgrade from the reliable heavy model to the flaky one.)

> So for the fallback to protect you, run with BOTH a light model (the tunnel)
> AND `CHATBOT_MODEL_HEAVY` + `ANTHROPIC_API_KEY` set. With only the open model
> and no heavy model, a dropped tunnel still fails the turn.

---

## Coming back after your SSH expired / next day
1. **T1:** `ssh azhengis@aiscalar`, then `tmux attach -t ollama`.
   - Still running? Nothing to do — detach (`Ctrl-b d`).
   - Gone (machine rebooted)? Re-run the T1 "start it fresh" block.
2. **T2:** reopen the tunnel (always needed — it's on your laptop).
3. **T3:** re-run the app command.

That's the whole "restart." No re-downloading, no reinstalling.

## Stopping
- App: `Ctrl-C` in Terminal 3.
- Tunnel: `Ctrl-C` in Terminal 2.
- Model server: leave it (or `tmux attach -t ollama`, then `Ctrl-C`).

## To go back to Claude (the vendor model)
Just run Terminal 3 **without** the `CHATBOT_MODEL`/`LLM_BASE_URL` lines (or with
your Claude settings). The app is model-agnostic; nothing else changes.
