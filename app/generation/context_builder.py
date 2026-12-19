import logging
from typing import Protocol

from app.generation.schemas import AssembledContext
from app.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

CHUNK_SEPARATOR = "\n\n---\n\n"


class TokenCounter(Protocol):
    def count_tokens(self, text: str) -> int: ...


class ContextBuilder:
    """Assemble ranked chunks into a prompt context under a token budget.

    Chunks are expected best-first (e.g. reranker output). Each one is
    prefixed with a numbered header carrying its source and page so the
    LLM can cite it. Duplicates are dropped; a chunk that does not fit in
    the remaining budget is skipped so a smaller one further down can
    still be used.
    """

    def __init__(
        self,
        tokenizer: TokenCounter,
        max_tokens: int = 3000,
        max_chunks: int = 8,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        if max_chunks <= 0:
            raise ValueError("max_chunks must be positive.")

        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_chunks = max_chunks

    @staticmethod
    def format_chunk(index: int, chunk: RetrievedChunk) -> str:
        header = f"[{index}] Source: {chunk.source}"
        if chunk.page is not None:
            header += f", page {chunk.page}"
        return f"{header}\n{chunk.text.strip()}"

    def build(self, chunks: list[RetrievedChunk]) -> AssembledContext:
        selected: list[RetrievedChunk] = []
        blocks: list[str] = []
        seen_ids: set[str] = set()
        token_count = 0
        separator_tokens = self.tokenizer.count_tokens(CHUNK_SEPARATOR)

        for chunk in chunks:
            if len(selected) >= self.max_chunks:
                break
            if chunk.id in seen_ids or not chunk.text.strip():
                continue

            block = self.format_chunk(len(selected) + 1, chunk)
            cost = self.tokenizer.count_tokens(block)
            if blocks:
                cost += separator_tokens

            if token_count + cost > self.max_tokens:
                logger.debug(
                    "Skipping chunk %s: %d tokens exceed remaining budget %d",
                    chunk.id,
                    cost,
                    self.max_tokens - token_count,
                )
                continue

            seen_ids.add(chunk.id)
            selected.append(chunk)
            blocks.append(block)
            token_count += cost

        logger.info(
            "Context assembled: %d/%d chunks, %d tokens (budget %d)",
            len(selected),
            len(chunks),
            token_count,
            self.max_tokens,
        )

        return AssembledContext(
            chunks=selected,
            context=CHUNK_SEPARATOR.join(blocks),
            token_count=token_count,
        )
