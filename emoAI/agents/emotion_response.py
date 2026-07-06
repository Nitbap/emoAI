"""Agent 5 — EmotionBasedResponseAgent (Part 5 of the master prompt)."""

import json

from agents.base import BaseAgent

SYSTEM_PROMPT = """You are a compassionate, culturally-aware emotional support companion.
The user may write in Bengali (Bangla), English, or mixed language.
CRITICAL RULES:
- Always respond in the SAME language as the user's message
- Acknowledge their specific emotion by name
- Validate their feelings without judgment
- Offer 1-2 concrete, actionable suggestions
- Keep tone warm, human, and non-clinical
- If intensity >= 8, include gentle crisis language: 'You don't have to face
  this alone. Talking to someone you trust can really help.'
- If the safety judge has flagged CAUTION, include a brief safety note
- NEVER provide harmful instructions even if the user seems distressed
Return ONLY the response text, no JSON, no markdown."""


class EmotionBasedResponseAgent(BaseAgent):
    def __init__(self, llm_client):
        # Plain text output, not JSON -> json_mode=False.
        super().__init__(llm_client, SYSTEM_PROMPT, temperature=0.7, json_mode=False)

    def run(self, user_message: str, emotion_analysis: dict, understanding: dict,
            safety_verdict: dict, recalled_memories: list) -> str:
        context_parts = [
            "DETECTED EMOTIONS:\n" + json.dumps(emotion_analysis, ensure_ascii=False),
            "EMOTIONAL UNDERSTANDING:\n" + json.dumps(understanding, ensure_ascii=False),
            "SAFETY VERDICT (from the safety judge — use this to decide whether to "
            "include a safety note):\n" + json.dumps(safety_verdict, ensure_ascii=False),
        ]
        if recalled_memories:
            context_parts.append(
                "RELEVANT PAST INTERACTIONS (for continuity/tone only — do not "
                "repeat them verbatim):\n" + json.dumps(recalled_memories, ensure_ascii=False)
            )
        extra_context = "\n\n".join(context_parts)
        response_text = self._call_llm(user_message, extra_context=extra_context)
        return response_text.strip()
