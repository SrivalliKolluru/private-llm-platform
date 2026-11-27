
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class DocumentRetriever:

    def __init__(self, data_path):

        self.data_path = Path(data_path)

        # Load documents
        with open(self.data_path, "r", encoding="utf-8") as file:
            self.documents = json.load(file)

        if not self.documents:
            raise ValueError("No documents found in the dataset.")

        # Load embedding model
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Prepare document text with metadata
        self.texts = [
            (
                f"{doc['college']} "
                f"{doc['state']} "
                f"{doc['session']} "
                f"{doc['type']} "
                f"{doc['content']}"
            )
            for doc in self.documents
        ]

        # BM25 keyword index
        self.tokenized_docs = [
            self.tokenize(text)
            for text in self.texts
        ]

        self.bm25 = BM25Okapi(self.tokenized_docs)

        # Generate document embeddings
        self.embeddings = self.model.encode(
            self.texts,
            normalize_embeddings=True
        )

    @staticmethod
    def tokenize(text):

        return re.findall(r"\b\w+\b", text.lower())

    def search(
        self,
        query,
        session=None,
        college=None,
        doc_type=None,
        top_k=5
    ):

        # Step 1: Apply metadata filters
        valid_indices = []

        for i, doc in enumerate(self.documents):

            if session and doc["session"].lower() != session.lower():
                continue

            if college and doc["college"].lower() != college.lower():
                continue

            if doc_type and doc["type"].lower() != doc_type.lower():
                continue

            valid_indices.append(i)

        # Return empty results if no matching documents
        if not valid_indices:
            return []

        # Step 2: BM25 keyword scores
        tokens = self.tokenize(query)

        bm25_scores = self.bm25.get_scores(tokens)

        # Step 3: Semantic similarity scores
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )[0]

        semantic_scores = np.dot(
            self.embeddings,
            query_embedding
        )

        # Step 4: Rank documents using BM25
        bm25_ranking = sorted(
            valid_indices,
            key=lambda i: bm25_scores[i],
            reverse=True
        )

        # Step 5: Rank documents using semantic similarity
        semantic_ranking = sorted(
            valid_indices,
            key=lambda i: semantic_scores[i],
            reverse=True
        )

        # Step 6: Reciprocal Rank Fusion
        combined_scores = {}

        for ranking in [bm25_ranking, semantic_ranking]:

            for rank, index in enumerate(ranking):

                combined_scores[index] = (
                    combined_scores.get(index, 0)
                    + 1 / (60 + rank + 1)
                )

        # Step 7: Select top matching documents
        final_indices = sorted(
            valid_indices,
            key=lambda i: combined_scores.get(i, 0),
            reverse=True
        )[:top_k]

        # Step 8: Return results with metadata
        return [
            {
                "id": self.documents[i]["id"],
                "college": self.documents[i]["college"],
                "state": self.documents[i]["state"],
                "session": self.documents[i]["session"],
                "type": self.documents[i]["type"],
                "content": self.documents[i]["content"],
                "score": combined_scores[i]
            }
            for i in final_indices
        ]

if __name__ == "__main__":

    retriever = DocumentRetriever("data/documents.json")

    test_cases = [
        {
            "question": "What is ABC Medical College tuition fee?",
            "college": "ABC Medical College",
            "session": "2026-27",
            "doc_type": "fee"
        },
        {
            "question": "What is ABC Medical College bond?",
            "college": "ABC Medical College",
            "session": "2026-27",
            "doc_type": "bond"
        },
        {
            "question": "What is ABC Medical College fee?",
            "college": "ABC Medical College",
            "session": "2027-28",
            "doc_type": "fee"
        }
    ]

    for number, test in enumerate(test_cases, 1):

        print(f"\nTEST CASE {number}")
        print("=" * 50)

        results = retriever.search(
            test["question"],
            college=test["college"],
            session=test["session"],
            doc_type=test["doc_type"],
            top_k=5
        )

        if results:
            for result in results:
                print("Document:", result["id"])
                print("Type:", result["type"])
                print("Content:", result["content"])
        else:
            print("No matching documents found.")


