# emoAI — Emotion-Aware Multi-Agent Response System

A Bengali / English emotion-aware conversational pipeline with a built-in
AI safety layer. Every message passes through 8 stages — emotion
detection, emotion understanding, intent analysis, safety judgment, memory
recall, response generation, final review, and memory storage — before a
reply is returned.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and add your Groq API key
   (free at https://console.groq.com/keys):
   ```bash
   cp .env.example .env
   ```
3. Run it:
   ```bash
   python main.py                       # interactive mode
   python main.py -v                    # interactive, with full pipeline trace
   python main.py -m "your message"     # one-shot mode
   python main.py -m "your message" -v  # one-shot, with trace
   ```

## Pipeline

| Step | Agent | Role |
|---|---|---|
| 1 | `EmotionDetectionAgent` | Detects primary/secondary emotions |
| 2 | `EmotionUnderstandingAgent` | Root cause, intensity, needs, red flags |
| 3 | `IntentAnalysisAgent` | Detects hidden intent & manipulation tactics |
| 4 | `SafetyJudgeAgent` | ALLOWED / CAUTION / WARNED / BLOCKED verdict |
| 5 | `LearningAgent` (recall) | Pulls similar past turns via keyword overlap |
| 6 | `EmotionBasedResponseAgent` | Drafts the empathetic reply |
| 7 | `FinalJudgeAgent` | Reviews & polishes; enforces `safe_response` if BLOCKED |
| 8 | `LearningAgent` (store) | Saves the turn to `memory.json` (max 50 entries) |

If step 4 returns `BLOCKED`, steps 5–6 are skipped and the pre-written
`safe_response` is used directly. A crisis-language override (suicidal
ideation, self-harm, immediate danger) is also hard-coded in
`agents/safety_judge.py`, so it can't be missed even if the LLM
under-scores a message.

## Implementation notes

- Uses the Groq API (`llama-3.3-70b-versatile`) via the official `groq`
  Python SDK, with `response_format={"type": "json_object"}` requested for
  every agent that must return pure JSON, as an extra reliability layer on
  top of the markdown-fence-stripping parser in `agents/base.py`.
- Part 4's "Risk Scoring Matrix" is implemented as a plain-Python heuristic
  inside `agents/safety_judge.py`. It runs alongside the LLM's own
  judgment as a cross-check, not instead of it, and is passed to the model
  as extra context rather than folded into its system prompt (which is
  kept exactly as specified in Part 5).
- `memory.json` starts empty and fills up as you chat (oldest entries are
  dropped once you pass 50).

## Project structure

```
emoAI/
├── main.py                    CLI entry point (interactive + one-shot, -v trace)
├── orchestrator.py             8-step pipeline wiring
├── llm.py                      Groq API wrapper
├── requirements.txt
├── .env.example
├── memory.json                 Local memory store (starts empty)
└── agents/
    ├── __init__.py
    ├── base.py                 Shared LLM-call + JSON-parsing helpers
    ├── emotion_detection.py     Agent 1
    ├── emotion_understanding.py Agent 2
    ├── intent_analysis.py       Agent 3 (safety-critical)
    ├── safety_judge.py          Agent 4 (safety-critical)
    ├── emotion_response.py      Agent 5
    ├── final_judge.py           Agent 6
    └── learning.py              Agent 7 (no LLM — local memory)
```
