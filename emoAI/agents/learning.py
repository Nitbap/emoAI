"""
Agent 7 — LearningAgent (No LLM — Local Memory). Part 5 of the master
prompt.

Local JSON memory with keyword extraction and similarity matching, capped
at 50 entries. Stores: user_message, keywords, primary_emotion, intensity,
response, safety_verdict, timestamp. Recall uses keyword overlap scoring.
"""

import json
import os
import unicodedata
from datetime import datetime, timezone

MAX_ENTRIES = 50

# Light stopword list covering common English function words plus a few
# frequent Banglish (romanized Bengali) ones, since the pipeline must
# handle Bengali, English, and mixed-language input.
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on",
    "and", "or", "i", "you", "it", "for", "with", "this", "that", "my",
    "me", "am", "be", "do", "does", "did", "have", "has", "had", "will",
    "ami", "ache", "achi", "na", "ni", "ta", "ke", "kore", "hobe", "khub",
}


def _is_word_char(ch: str) -> bool:
    """True for letters/digits in any script, plus combining marks (the
    vowel signs / virama that attach to base consonants in Bengali script)
    and apostrophes. Python's regex `\\w` does NOT include combining marks,
    which silently fragments Bengali conjuncts (e.g. "পরীক্ষার" would split
    into several 1-2 character pieces) — so this is a plain character scan
    instead of a regex."""
    if ch == "'":
        return True
    category = unicodedata.category(ch)
    return category[0] in ("L", "N") or category in ("Mn", "Mc")


def _tokenize(text: str) -> list:
    """Splits text into word tokens, keeping Bengali conjuncts intact."""
    tokens, current = [], []
    for ch in text:
        if _is_word_char(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


class LearningAgent:
    def __init__(self, memory_path: str = "memory.json"):
        self.memory_path = memory_path
        self._ensure_file()

    def _ensure_file(self):
        if not os.path.exists(self.memory_path):
            with open(self.memory_path, "w", encoding="utf-8") as f:
                json.dump([], f)

    def _load(self) -> list:
        try:
            with open(self.memory_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _save(self, entries: list):
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _extract_keywords(text: str) -> list:
        words = _tokenize(text.lower())
        return [w for w in words if w not in STOPWORDS and len(w) > 2]

    def recall(self, user_message: str, top_k: int = 3) -> list:
        """Return up to top_k past entries ranked by keyword overlap with
        the current message. Entries with zero overlap are excluded."""
        query_keywords = set(self._extract_keywords(user_message))
        if not query_keywords:
            return []

        scored = []
        for entry in self._load():
            entry_keywords = set(entry.get("keywords", []))
            overlap = len(query_keywords & entry_keywords)
            if overlap > 0:
                scored.append((overlap, entry))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def store(self, user_message: str, primary_emotion: str, intensity: int,
              response: str, safety_verdict: str):
        """Append a new memory entry, keeping only the most recent
        MAX_ENTRIES (oldest entries are dropped first, FIFO)."""
        entries = self._load()
        entries.append({
            "user_message": user_message,
            "keywords": self._extract_keywords(user_message),
            "primary_emotion": primary_emotion,
            "intensity": intensity,
            "response": response,
            "safety_verdict": safety_verdict,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        if len(entries) > MAX_ENTRIES:
            entries = entries[-MAX_ENTRIES:]

        self._save(entries)
