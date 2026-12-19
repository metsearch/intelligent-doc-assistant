
import json
from pathlib import Path

from ranx import Qrels


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "datasets"


def load_questions() -> list[dict]:
    path = DATASET_DIR / "questions.json"

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def load_qrels() -> Qrels:
    path = DATASET_DIR / "qrels.json"

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    return Qrels(data)


def validate_dataset() -> None:
    questions = load_questions()
    qrels = load_qrels()

    query_ids = {item["query_id"] for item in questions}
    qrels_ids = set(qrels.qrels.keys())

    missing = query_ids - qrels_ids

    if missing:
        raise ValueError(
            f"Missing relevance judgments for queries: {missing}"
        )

    print(f"Dataset validated: {len(questions)} questions.")
