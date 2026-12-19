
import logging

from app.core.logging import setup_logging
from app.ingestion.tokenizer import DocumentTokenizer

setup_logging()

logger = logging.getLogger(__name__)


def main() -> None:
    tokenizer = DocumentTokenizer()

    fr_text = (
        "Les modèles de langage utilisent des réseaux "
        "de neurones basés sur l'architecture Transformer."
    )
    en_text = (
        "Language models use neural networks based on the "
        "Transformer architecture."
    )

    fr_token_ids = tokenizer.encode(fr_text)
    en_token_ids = tokenizer.encode(en_text)
    fr_tokens = tokenizer.tokenize(fr_text)
    en_tokens = tokenizer.tokenize(en_text)
    fr_decoded_text = tokenizer.decode(fr_token_ids)
    en_decoded_text = tokenizer.decode(en_token_ids)

    logger.info("Original text (FR): %s | (EN): %s", fr_text, en_text)
    logger.info(
        "Token count (FR): %d | (EN): %d",
        len(fr_token_ids),
        len(en_token_ids),
    )
    logger.info("Token IDs (FR): %s | (EN): %s", fr_token_ids, en_token_ids)
    logger.info("Tokens (FR): %s | (EN): %s", fr_tokens, en_tokens)
    logger.info(
        "Decoded text (FR): %s | (EN): %s",
        fr_decoded_text,
        en_decoded_text,
    )

    return tokenizer, fr_text, en_text


def compare_text_lengths(
    text: str,
    tokenizer: DocumentTokenizer,
) -> None:
    character_count = len(text)
    word_count = len(text.split())
    token_count = tokenizer.count_tokens(text)

    logger.info("Characters: %d", character_count)
    logger.info("Words: %d", word_count)
    logger.info("Tokens: %d", token_count)



if __name__ == "__main__":
    tokenizer, fr_text, en_text = main()
    compare_text_lengths(fr_text, tokenizer)
    compare_text_lengths(en_text, tokenizer)