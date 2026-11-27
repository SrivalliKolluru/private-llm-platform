
import json
import re
import sys
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[2]
NEET_DIR = PROJECT_DIR / "neet_assistant"

sys.path.insert(0, str(NEET_DIR))

from retrieval import DocumentRetriever
from answer_generator import AnswerGenerator


QUESTIONS_FILE = NEET_DIR / "evaluation" / "evaluation_questions.json"
DOCUMENTS_FILE = PROJECT_DIR / "data" / "documents.json"
RESULTS_FILE = NEET_DIR / "evaluation" / "evaluation_results.json"
REPORT_FILE = NEET_DIR / "evaluation" / "evaluation_report.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_doc_id(item):
    """Extract document ID from common retrieval result formats."""
    if isinstance(item, dict):
        for key in ("doc_id", "document_id", "id"):
            if key in item:
                return str(item[key])

        for key in ("document", "metadata", "source"):
            if key in item:
                result = get_doc_id(item[key])
                if result:
                    return result

    for attribute in ("doc_id", "document_id", "id"):
        value = getattr(item, attribute, None)
        if value is not None:
            return str(value)

    for attribute in ("document", "metadata", "source"):
        value = getattr(item, attribute, None)
        if value is not None:
            result = get_doc_id(value)
            if result:
                return result

    return None


def get_answer_text(result):
    """Convert different answer-generator outputs into text."""
    if isinstance(result, str):
        return result

    if isinstance(result, dict):
        for key in ("answer", "response", "output", "text"):
            if key in result:
                return str(result[key])

    return str(result)


def is_refusal(answer):
    text = answer.lower()

    refusal_phrases = [
        "cannot answer",
        "can't answer",
        "not available",
        "no information",
        "please specify",
        "unable to answer",
        "answer blocked",
        "not found",
        "do not have",
    ]

    return any(phrase in text for phrase in refusal_phrases)


def main():
    print("\nStarting NEET.info evaluation...\n")

    questions = load_json(QUESTIONS_FILE)
    documents = load_json(DOCUMENTS_FILE)

    document_map = {
        str(doc["id"]): doc
        for doc in documents
    }

    retriever = DocumentRetriever(str(DOCUMENTS_FILE))
    assistant = AnswerGenerator()

    results = []

    recall_values = []
    reciprocal_ranks = []
    citation_values = []
    numeric_values = []

    correct_refusals = 0
    unanswerable_count = 0

    for question in questions:
        question_text = question["question"]
        relevant_ids = set(question["relevant_doc_ids"])

        print(f"Evaluating question {question['id']}: {question_text}")

        # Retrieval evaluation
        retrieved = retriever.search(question_text, top_k=5)

        retrieved_ids = []
        for item in retrieved:
            doc_id = get_doc_id(item)
            if doc_id:
                retrieved_ids.append(doc_id)

        # Recall@5 and MRR for answerable questions
        if question["answerable"]:
            hits = [
                index + 1
                for index, doc_id in enumerate(retrieved_ids)
                if doc_id in relevant_ids
            ]

            recall_values.append(
                1.0 if hits else 0.0
            )

            reciprocal_ranks.append(
                1.0 / hits[0] if hits else 0.0
            )

        # Generate answer
        generated = assistant.answer_question(question_text)
        answer = get_answer_text(generated)

        # Extract citations
        cited_ids = set(
            re.findall(r"\[(DOC\d+)\]", answer)
        )

        # Citation precision and numeric faithfulness
        if question["answerable"]:
            if cited_ids:
                correct_citations = cited_ids.intersection(relevant_ids)
                citation_values.append(
                    len(correct_citations) / len(cited_ids)
                )
            else:
                citation_values.append(0.0)

            # Check expected numbers against the generated answer
            expected_numbers = question["expected_numeric"]
            numeric_pass = all(
                number in answer.replace(",", "")
                for number in expected_numbers
            )

            numeric_values.append(
                1.0 if numeric_pass else 0.0
            )

        # Refusal accuracy for unanswerable questions
        if not question["answerable"]:
            unanswerable_count += 1

            if is_refusal(answer):
                correct_refusals += 1

        results.append({
            "question_id": question["id"],
            "question": question_text,
            "answerable": question["answerable"],
            "expected_documents": list(relevant_ids),
            "retrieved_documents": retrieved_ids,
            "citations": list(cited_ids),
            "generated_answer": answer,
            "correct_refusal": (
                is_refusal(answer)
                if not question["answerable"]
                else None
            ),
        })

    # Calculate final metrics
    def average(values):
        return sum(values) / len(values) if values else 0.0

    report = {
        "total_questions": len(questions),
        "answerable_questions": sum(
            q["answerable"] for q in questions
        ),
        "unanswerable_questions": unanswerable_count,
        "Recall@5": round(average(recall_values), 4),
        "MRR": round(average(reciprocal_ranks), 4),
        "Citation_Precision": round(average(citation_values), 4),
        "Numeric_Faithfulness": round(average(numeric_values), 4),
        "Refusal_Accuracy": round(
            correct_refusals / unanswerable_count
            if unanswerable_count else 0.0,
            4
        ),
        "correct_refusals": correct_refusals,
        "unanswerable_count": unanswerable_count,
    }

    # Save detailed results
    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== NEET EVALUATION RESULTS ==========")

    for metric, value in report.items():
        print(f"{metric}: {value}")

    print("\nDetailed results saved to:")
    print(RESULTS_FILE)

    print("\nEvaluation report saved to:")
    print(REPORT_FILE)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
