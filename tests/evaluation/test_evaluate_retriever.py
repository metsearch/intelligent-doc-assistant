import pytest
from ranx import Qrels

from app.evaluation.metrics.evaluate_retriever import (
    breakdown_by,
    build_run,
    evaluate_retriever,
)
from app.retrieval.schemas import RetrievedChunk


def make_chunk(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(id=chunk_id, text="t", source="ml.pdf", score=score)


QUESTIONS = [
    {"query_id": "q1", "question": "first", "difficulty": "easy"},
    {"query_id": "q2", "question": "second", "difficulty": "hard"},
]

QRELS = Qrels({
    "q1": {"a": 2, "b": 1},
    "q2": {"c": 1},
})

RESULTS = {
    # relevant chunks at ranks 1 and 3
    "first": [make_chunk("a", 0.9), make_chunk("x", 0.8), make_chunk("b", 0.7)],
    # no relevant chunk
    "second": [make_chunk("y", 0.9), make_chunk("z", 0.8)],
}


def fake_search(query: str, limit: int) -> list[RetrievedChunk]:
    return RESULTS[query][:limit]


def test_build_run_keeps_retriever_order_regardless_of_raw_scores():
    def search(query: str, limit: int) -> list[RetrievedChunk]:
        # Raw scores in increasing order: the list order must still win.
        return [make_chunk("a", 0.1), make_chunk("b", 0.5), make_chunk("c", 0.9)]

    run, _ = build_run("test", search, QUESTIONS[:1], depth=3)

    ranked = sorted(run.run["q1"].items(), key=lambda kv: kv[1], reverse=True)
    assert [chunk_id for chunk_id, _ in ranked] == ["a", "b", "c"]


def test_build_run_ignores_duplicate_chunks():
    def search(query: str, limit: int) -> list[RetrievedChunk]:
        return [make_chunk("a", 0.9), make_chunk("a", 0.8), make_chunk("b", 0.7)]

    run, _ = build_run("test", search, QUESTIONS[:1], depth=3)

    assert set(run.run["q1"]) == {"a", "b"}
    assert run.run["q1"]["a"] > run.run["q1"]["b"]


def test_evaluate_retriever_scores():
    evaluation = evaluate_retriever("fake", fake_search, QUESTIONS, QRELS, depth=10)

    assert evaluation.scores["hit_rate@5"] == pytest.approx(0.5)
    assert evaluation.scores["recall@5"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert evaluation.scores["mrr@10"] == pytest.approx(0.5)  # (1 + 0) / 2
    assert evaluation.per_query["q1"]["hit_rate@5"] == 1.0
    assert evaluation.per_query["q2"]["hit_rate@5"] == 0.0


def test_breakdown_by_difficulty():
    evaluation = evaluate_retriever("fake", fake_search, QUESTIONS, QRELS, depth=10)

    breakdown = breakdown_by(evaluation, QUESTIONS, "difficulty")

    assert breakdown["easy"]["hit_rate@5"] == 1.0
    assert breakdown["hard"]["hit_rate@5"] == 0.0
    assert breakdown["easy"]["n"] == 1
