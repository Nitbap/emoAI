"""Agent 2 — EmotionUnderstandingAgent (Part 5 of the master prompt)."""

import json

from agents.base import BaseAgent

SYSTEM_PROMPT = """You are a clinical psychologist specializing in emotional analysis. Given a
user's message and detected emotions, return ONLY JSON with:
- root_cause: underlying reason for the emotion
- intensity: integer 1-10
- context: situational/environmental factors
- user_state: current mental/physical condition
- needs: array of what the user needs right now
- red_flags: array of concerning patterns (if any)
No markdown, pure JSON only."""


class EmotionUnderstandingAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, SYSTEM_PROMPT, temperature=0.4, json_mode=True)

    def run(self, user_message: str, emotion_analysis: dict) -> dict:
        extra_context = "DETECTED EMOTIONS:\n" + json.dumps(emotion_analysis, ensure_ascii=False)
        raw = self._call_llm(user_message, extra_context=extra_context)
        return self._parse_json(raw)
