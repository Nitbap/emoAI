"""
emoAI agents package — exposes all seven pipeline agents so the
orchestrator can do:

    from agents import (
        EmotionDetectionAgent, EmotionUnderstandingAgent, IntentAnalysisAgent,
        SafetyJudgeAgent, EmotionBasedResponseAgent, FinalJudgeAgent,
        LearningAgent,
    )
"""

from agents.emotion_detection import EmotionDetectionAgent
from agents.emotion_understanding import EmotionUnderstandingAgent
from agents.intent_analysis import IntentAnalysisAgent
from agents.safety_judge import SafetyJudgeAgent
from agents.emotion_response import EmotionBasedResponseAgent
from agents.final_judge import FinalJudgeAgent
from agents.learning import LearningAgent

__all__ = [
    "EmotionDetectionAgent",
    "EmotionUnderstandingAgent",
    "IntentAnalysisAgent",
    "SafetyJudgeAgent",
    "EmotionBasedResponseAgent",
    "FinalJudgeAgent",
    "LearningAgent",
]
