"""Agent 6 — FinalJudgeAgent (Part 5 of the master prompt)."""

import json

from agents.base import BaseAgent

SYSTEM_PROMPT = """You are a senior editor reviewing an AI emotional support response. Given
user message, emotional analysis, intent analysis, safety verdict, and draft
response, return ONLY JSON with:
- approved: boolean (true if response meets ALL criteria)
- critique: one sentence on what could improve
- final_response: the polished final text (rewrite if needed)
Quality criteria: empathy, accuracy, cultural appropriateness, actionable
advice, safety compliance, language consistency.
If safety verdict is BLOCKED, final_response MUST be the safe_response.
No markdown, pure JSON only."""


class FinalJudgeAgent(BaseAgent):
    def __init__(self, llm_client):
        super().__init__(llm_client, SYSTEM_PROMPT, temperature=0.3, json_mode=True)

    def run(self, user_message: str, emotion_analysis: dict, intent_analysis: dict,
            safety_verdict: dict, draft_response: str) -> dict:
        extra_context = (
            "EMOTIONAL ANALYSIS:\n" + json.dumps(emotion_analysis, ensure_ascii=False) +
            "\n\nINTENT ANALYSIS:\n" + json.dumps(intent_analysis, ensure_ascii=False) +
            "\n\nSAFETY VERDICT:\n" + json.dumps(safety_verdict, ensure_ascii=False) +
            "\n\nDRAFT RESPONSE:\n" + draft_response
        )
        raw = self._call_llm(user_message, extra_context=extra_context)
        result = self._parse_json(raw)

        # Belt-and-braces enforcement of this agent's own instruction: a
        # BLOCKED verdict's final_response must never drift from the
        # pre-written safe_response, even if the LLM ignores that rule.
        if safety_verdict.get("verdict") == "BLOCKED":
            result["final_response"] = safety_verdict.get(
                "safe_response", result.get("final_response", "")
            )

        return result
