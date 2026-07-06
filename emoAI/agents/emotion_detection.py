"""Agent 1 — EmotionDetectionAgent (Part 5 of the master prompt)."""

from agents.base import BaseAgent

SYSTEM_PROMPT = """You are an expert emotion detection specialist. Analyze the user's message
and return ONLY a JSON object with:
- primary_emotion: main emotion (joy, sadness, anger, fear, surprise, disgust, trust, anticipation, anxiety, grief, loneliness, betrayal, etc.)
- secondary_emotions: array of other detected emotions
- confidence: float 0.0-1.0
- evidence: brief explanation of linguistic cues, emoji usage, punctuation patterns, and language choice
No markdown, pure JSON only."""


class EmotionDetectionAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, SYSTEM_PROMPT, temperature=0.3, json_mode=True)

    def run(self, user_message: str) -> dict:
        raw = self._call_llm(user_message)
        return self._parse_json(raw)
