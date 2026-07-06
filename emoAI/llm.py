"""
llm.py — thin wrapper around the Groq API used by every agent in the emoAI
pipeline. Centralizing the client here means individual agents never talk
to the network directly; they just call `LLMClient.complete(...)`.

Model: llama-3.3-70b-versatile (per Part 7 of the master prompt).
"""

import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"
DEFAULT_MAX_TOKENS = 1536


class LLMClient:
    """Wraps a Groq chat-completions call behind a single `complete()` method."""

    def __init__(self, model: str = DEFAULT_MODEL, api_key: str = None):
        api_key = api_key or os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY not found. Copy .env.example to .env and add your "
                "own key (free at https://console.groq.com/keys)."
            )
        self.client = Groq(api_key=api_key)
        self.model = model

    def complete(
        self,
        system_prompt: str,
        user_content: str,
        temperature: float = 0.3,
        max_tokens: int = None,
        json_mode: bool = True,
    ) -> str:
        """
        Sends one system + one user message to the model and returns the raw
        text of the reply. When `json_mode` is True, Groq's `json_object`
        response format is requested as an extra reliability layer — every
        JSON-returning agent's system prompt already instructs "Return ONLY
        JSON", which is what json_object mode requires. This does NOT replace
        the markdown-fence-stripping parser in agents/base.py (Part 7 asks
        for that explicitly); it just makes malformed output less likely.
        """
        kwargs = dict(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=temperature,
            max_tokens=max_tokens or DEFAULT_MAX_TOKENS,
        )
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surface a clean error to the CLI
            raise RuntimeError(f"Groq API call failed: {exc}") from exc

        return response.choices[0].message.content
