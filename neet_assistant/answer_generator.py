
import re

from retrieval import DocumentRetriever
from numeric_guard import verify_answer


class AnswerGenerator:

    def __init__(self):
        self.retriever = DocumentRetriever("data/documents.json")

    def answer_question(self, question):

        question_lower = question.lower()

        # 1. Identify academic session
        session_match = re.search(
            r"20\d{2}-\d{2}", question
        )

        if not session_match:
            return (
                "I cannot answer safely. "
                "Please specify the academic session."
            )

        session = session_match.group()

        # 2. Identify college
        college = None

        for doc in self.retriever.documents:
            name = doc["college"]

            if name.lower() in question_lower:
                college = name
                break

        if not college:
            return (
                "I cannot answer safely. "
                "The college is not identified in the available sources."
            )

        # 3. Identify unsupported fee categories first
        unsupported_categories = [
            "hostel",
            "hostel fee",
            "hostel charges",
            "mess fee",
            "transport fee",
            "bus fee",
            "tuition waiver",
            "scholarship",
            "cutoff",
            "cut-off",
            "ranking",
            "rank",
            "placement",
        ]

        if any(
            word in question_lower
            for word in unsupported_categories
        ):
            return (
                "I cannot answer safely because "
                "this specific information is not available "
                "in the source documents."
            )

        # 4. Identify supported information type
        if any(
            word in question_lower
            for word in ["bond", "service obligation"]
        ):
            doc_type = "bond"

        elif any(
            word in question_lower
            for word in ["fee", "tuition", "fees"]
        ):
            doc_type = "fee"

        elif any(
            word in question_lower
            for word in ["admission document", "admission documents"]
        ):
            doc_type = "admission"

        else:
            return (
                "I cannot answer safely. "
                "Please specify whether you need fee, bond, "
                "or admission information."
            )

        # 5. Retrieve relevant documents
        results = self.retriever.search(
            question,
            session=session,
            top_k=len(self.retriever.documents)
        )

        # 6. Apply strict metadata filters
        cited_documents = [
            doc for doc in results
            if doc["college"] == college
            and doc["session"] == session
            and doc["type"] == doc_type
        ]

        # 7. Refuse if evidence is unavailable
        if not cited_documents:
            return (
                "I cannot answer this question because "
                "the requested information is not available "
                "in the matching source documents."
            )

        # 8. Build grounded answer
        source_texts = [
            doc["content"] for doc in cited_documents
        ]

        answer_text = "\n".join(source_texts)

        # 9. Verify every number against cited sources
        verification = verify_answer(
            answer_text,
            source_texts
        )

        if not verification["verified"]:
            return (
                "ANSWER BLOCKED: Numeric verification failed. "
                + str(verification["unsupported_numbers"])
            )

        # 10. Attach citations
        citations = ", ".join(
            f"[{doc['id']}]" for doc in cited_documents
        )

        return (
            answer_text
            + "\nSources: "
            + citations
        )


if __name__ == "__main__":

    assistant = AnswerGenerator()

    print("\n================================")
    print(" NEET.INFO COUNSELLOR ASSIST")
    print("================================")

    while True:

        question = input(
            "\nAsk your question (type exit to quit): "
        )

        if question.lower().strip() == "exit":
            print("Thank you!")
            break

        response = assistant.answer_question(question)

        print("\nANSWER:")
        print(response)
        print("-" * 50)
