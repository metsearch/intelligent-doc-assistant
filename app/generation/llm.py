import logging
import re
from collections.abc import Iterator

from langchain_openai import ChatOpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks some models emit even with reasoning off."""
    return _THINK_BLOCK.sub("", text).strip()


class LLMService:
    def __init__(
        self,
        model_name: str = settings.LLM_MODEL_NAME,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        api_key: str | None = settings.OPENAI_API_KEY,
        timeout: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set (add it to .env).")

        self.model_name = model_name

        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

        logger.info(
            "LLM initialized: model=%s",
            model_name,
        )

    def generate(self, messages) -> str:
        response = self.llm.invoke(messages)

        logger.info(
            "LLM generation completed: model=%s",
            self.model_name,
        )

        return strip_thinking(response.content)

    def stream(self, messages) -> Iterator[str]:
        """Yield the answer token by token as the model produces it.

        No <think> stripping here: OpenAI non-reasoning models don't emit them.
        """
        for chunk in self.llm.stream(messages):
            if chunk.content:
                yield chunk.content

        logger.info(
            "LLM streaming completed: model=%s",
            self.model_name,
        )
