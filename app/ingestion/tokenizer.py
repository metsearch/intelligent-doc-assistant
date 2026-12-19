
import logging

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from app.core.config import settings

logger = logging.getLogger(__name__)


class DocumentTokenizer:
    def __init__(
        self,
        model_name: str = settings.TOKENIZER_MODEL_NAME,
    ) -> None:
        self.model_name = model_name

        self.tokenizer: PreTrainedTokenizerBase = (
            AutoTokenizer.from_pretrained(model_name)
        )

        logger.info(
            "Tokenizer loaded successfully: %s",
            model_name,
        )

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(
            text,
            add_special_tokens=True,
        )

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def tokenize(self, text: str) -> list[str]:
        token_ids = self.encode(text)

        return self.tokenizer.convert_ids_to_tokens(
            token_ids
        )
