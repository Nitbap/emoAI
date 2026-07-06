"""
BaseAgent — shared functionality for every LLM-backed agent in the emoAI
pipeline. Provides one entry point for calling the LLM (`_call_llm`) and a
robust JSON parser (`_parse_json`) that strips markdown code fences before
decoding, per Part 7 of the master prompt.
"""

import json
import re


class BaseAgent:
    """
    Base class for all emoAI agents.

    Subclasses set `system_prompt` / `temperature` / `json_mode` via
    super().__init__(...), then call:
      - self._call_llm(user_message, extra_context=...) to get a raw
        text completion from the LLM
      - self._parse_json(raw_text) to safely turn a JSON-returning
        agent's reply into a Python dict
    """

    def __init__(self, llm_client, system_prompt: str, temperature: float = 0.3,
                 json_mode: bool = True):
        self.llm_client = llm_client
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.json_mode = json_mode

    def _call_llm(self, user_message: str, extra_context: str = "", max_tokens: int = None) -> str:
        """
        Sends the system prompt + user message (plus any extra_context, e.g.
        outputs from earlier pipeline steps) to the LLM and returns the raw
        text response. extra_context is appended to the USER turn, never the
        system prompt, so every agent's system prompt stays exactly as
        specified in Part 5.
        """
        user_content = user_message
        if extra_context:
            user_content = f"{extra_context}\n\n---\n\nUSER MESSAGE:\n{user_message}"

        return self.llm_client.complete(
            system_prompt=self.system_prompt,
            user_content=user_content,
            temperature=self.temperature,
            max_tokens=max_tokens,
            json_mode=self.json_mode,
        )

    @staticmethod
    def _parse_json(raw_text: str) -> dict:
        """
        Strips ```json ... ``` / ``` ... ``` fences (if present anywhere in
        the reply) and parses what's left as JSON. Falls back to extracting
        the outermost {...} block if a direct parse still fails, so stray
        prose before/after the JSON doesn't break the pipeline.
        """
        if not raw_text or not raw_text.strip():
            raise ValueError("Cannot parse JSON from an empty LLM response.")

        text = raw_text.strip()

        fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if fence_match:
            text = fence_match.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Could not parse JSON even after fallback extraction: {exc}\n"
                    f"Raw LLM response was:\n{raw_text}"
                ) from exc

        raise ValueError(f"No JSON object found in LLM response:\n{raw_text}")
