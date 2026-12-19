import logging
from collections.abc import Iterator

from langchain_core.runnables import (
    RunnableLambda,
    RunnablePassthrough,
)

from app.generation.context_builder import ContextBuilder
from app.generation.llm import LLMService
from app.generation.prompts import build_rag_prompt
from app.generation.schemas import AssembledContext, GenerationResult

logger = logging.getLogger(__name__)


class RAGGenerationService:
    def __init__(
        self,
        retriever,
        reranking_service,
        context_builder: ContextBuilder,
        llm_service: LLMService,
        retrieval_k: int = 20,
    ) -> None:
        self.retriever = retriever
        self.reranking_service = reranking_service
        self.context_builder = context_builder
        self.llm_service = llm_service
        self.retrieval_k = retrieval_k

        self.prompt = build_rag_prompt()
        self.context_chain = self._build_context_chain()
        self.chain = self._build_chain()

    def _build_context_chain(self):
        """Steps 1-3: everything before the LLM, shared by generate and stream."""
        # 1. Retrieval
        retrieval_step = RunnableLambda(
            lambda data: self.retriever.search(
                data["question"],
                limit=self.retrieval_k,
            )
        )

        # 2. Reranking
        reranking_step = RunnableLambda(
            lambda data: self.reranking_service.rerank(
                query=data["question"],
                chunks=data["retrieved_chunks"],
            )
        )

        # 3. Context assembly
        context_step = RunnableLambda(
            lambda data: self.context_builder.build(
                data["reranked_chunks"]
            )
        )

        return (
            RunnablePassthrough.assign(
                retrieved_chunks=retrieval_step
            )
            .assign(
                reranked_chunks=reranking_step
            )
            .assign(
                assembled_context=context_step
            )
            .assign(
                context=RunnableLambda(
                    lambda data: data["assembled_context"].context
                )
            )
        )

    def _build_chain(self):
        # 4. LLM generation
        # Go through LLMService.generate (not .llm directly) so that
        # <think> blocks are stripped from the answer.
        generation_step = self.prompt | RunnableLambda(
            self.llm_service.generate
        )

        return self.context_chain.assign(answer=generation_step)

    @staticmethod
    def _check_question(question: str) -> None:
        if not question.strip():
            raise ValueError("Question cannot be empty.")

    def generate(self, question: str) -> GenerationResult:
        self._check_question(question)

        result = self.chain.invoke(
            {"question": question}
        )

        assembled_context = result["assembled_context"]

        logger.info(
            "RAG generation completed: question=%s, chunks=%d",
            question,
            len(assembled_context.chunks),
        )

        return GenerationResult(
            question=question,
            answer=result["answer"],
            context=assembled_context.context,
            chunks=assembled_context.chunks,
            token_count=assembled_context.token_count,
        )

    def stream(
        self, question: str
    ) -> tuple[AssembledContext, Iterator[str]]:
        """Run retrieval, reranking and context assembly, then stream the answer.

        Returns the assembled context (sources are known before the first
        token) and an iterator over the answer's text pieces.
        """
        self._check_question(question)

        data = self.context_chain.invoke({"question": question})
        assembled_context = data["assembled_context"]
        messages = self.prompt.invoke(data)

        logger.info(
            "RAG context ready, streaming answer: question=%s, chunks=%d",
            question,
            len(assembled_context.chunks),
        )

        return assembled_context, self.llm_service.stream(messages)
