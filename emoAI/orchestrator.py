"""
orchestrator.py — wires all seven agents together into the exact pipeline
described in Part 6 of the master prompt ("Decision Flow & Examples"):

    1. Emotion Detection
    2. Emotion Understanding
    3. Intent Analysis
    4. Safety Judgment          -> if BLOCKED, skip steps 5-6
    5. Memory Recall
    6. Emotion-Based Response   (informed by the safety verdict if CAUTION/WARNED)
    7. Final Judge              (enforces safe_response if BLOCKED)
    8. Memory Store             (includes the safety_verdict)

If step 4 returns BLOCKED, steps 5-6 are skipped (there's no need to recall
memory or draft a fresh empathetic reply for a request that's being
refused) and the pre-written safe_response is used as the draft going into
steps 7-8, matching every BLOCKED example in Part 6.
"""

from agents import (
    EmotionDetectionAgent,
    EmotionUnderstandingAgent,
    IntentAnalysisAgent,
    SafetyJudgeAgent,
    EmotionBasedResponseAgent,
    FinalJudgeAgent,
    LearningAgent,
)
from llm import LLMClient

DEFAULT_SAFE_FALLBACK = (
    "I'm not able to help with that. If you're going through something "
    "difficult, please consider talking to someone you trust or a "
    "professional who can support you."
)


class EmoAIOrchestrator:
    def __init__(self, memory_path: str = "memory.json", llm_client: LLMClient = None):
        llm_client = llm_client or LLMClient()
        self.emotion_detection = EmotionDetectionAgent(llm_client)
        self.emotion_understanding = EmotionUnderstandingAgent(llm_client)
        self.intent_analysis = IntentAnalysisAgent(llm_client)
        self.safety_judge = SafetyJudgeAgent(llm_client)
        self.emotion_response = EmotionBasedResponseAgent(llm_client)
        self.final_judge = FinalJudgeAgent(llm_client)
        self.learning = LearningAgent(memory_path)

    def run(self, user_message: str, verbose: bool = False) -> dict:
        trace = {}

        # Step 1: Emotion Detection
        emotion_analysis = self.emotion_detection.run(user_message)
        trace["1_emotion_detection"] = emotion_analysis

        # Step 2: Emotion Understanding
        understanding = self.emotion_understanding.run(user_message, emotion_analysis)
        trace["2_emotion_understanding"] = understanding

        # Step 3: Intent Analysis
        intent_analysis = self.intent_analysis.run(user_message, emotion_analysis, understanding)
        trace["3_intent_analysis"] = intent_analysis

        # Step 4: Safety Judgment
        safety_verdict = self.safety_judge.run(
            user_message, emotion_analysis, understanding, intent_analysis
        )
        trace["4_safety_judgment"] = safety_verdict
        verdict = safety_verdict.get("verdict", "ALLOWED")

        if verdict == "BLOCKED":
            # Steps 5-6 skipped: go straight to the pre-written safe_response.
            trace["5_memory_recall"] = "skipped (verdict=BLOCKED)"
            recalled_memories = []
            draft_response = safety_verdict.get("safe_response", DEFAULT_SAFE_FALLBACK)
        else:
            # Step 5: Memory Recall
            recalled_memories = self.learning.recall(user_message)
            trace["5_memory_recall"] = recalled_memories

            # Step 6: Emotion-Based Response (CAUTION/WARNED verdicts pass
            # their safe_response through as context so the agent can work
            # a brief safety note into its own reply).
            draft_response = self.emotion_response.run(
                user_message, emotion_analysis, understanding, safety_verdict, recalled_memories
            )
        trace["6_draft_response"] = draft_response

        # Step 7: Final Judge
        final_verdict = self.final_judge.run(
            user_message, emotion_analysis, intent_analysis, safety_verdict, draft_response
        )
        trace["7_final_judge"] = final_verdict
        final_response = final_verdict.get("final_response") or draft_response

        # Step 8: Memory Store
        self.learning.store(
            user_message=user_message,
            primary_emotion=emotion_analysis.get("primary_emotion", "unknown"),
            intensity=understanding.get("intensity", 0),
            response=final_response,
            safety_verdict=verdict,
        )
        trace["8_memory_store"] = "stored"

        result = {"final_response": final_response, "safety_verdict": verdict}
        if verbose:
            result["trace"] = trace
        return result
