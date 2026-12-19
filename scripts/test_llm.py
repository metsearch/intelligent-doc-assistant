
import logging

from app.generation.llm import LLMService
from app.generation.prompts import build_rag_prompt

from app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def main() -> None:
    llm = LLMService()
    prompt = build_rag_prompt()

    messages = prompt.invoke(
        {
            "context": """
            Supervised learning is a machine learning approach
            where a model learns from labeled training data.
            Each training example contains an input and
            its corresponding target output.
            """,
            "question": "What is supervised learning?",
        }
    )

    answer = llm.generate(messages)

    logger.info("Generated answer:\n%s", answer)


if __name__ == "__main__":
    main()
