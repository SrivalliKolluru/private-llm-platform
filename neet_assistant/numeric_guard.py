
import re


def extract_numbers(text):
    """Extract numeric values from text."""
    return set(
        re.findall(r"\d+(?:,\d+)*(?:\.\d+)?", text)
    )


def verify_answer(answer, cited_documents):
    """
    Check whether every number in the answer
    appears in at least one cited source.
    """

    answer_numbers = extract_numbers(answer)

    source_text = " ".join(cited_documents)
    source_numbers = extract_numbers(source_text)

    unsupported_numbers = answer_numbers - source_numbers

    if unsupported_numbers:
        return {
            "verified": False,
            "message": "Answer blocked: unsupported numbers found.",
            "unsupported_numbers": sorted(unsupported_numbers)
        }

    return {
        "verified": True,
        "message": "Answer passed numeric verification.",
        "unsupported_numbers": []
    }


if __name__ == "__main__":

    source = [
        "ABC Medical College tuition fee for 2026-27 is INR 1350000 per year."
    ]

    correct_answer = (
        "ABC Medical College fee for 2026-27 is INR 1350000 per year."
    )

    incorrect_answer = (
        "ABC Medical College fee for 2026-27 is INR 1500000 per year."
    )

    print("TEST 1: Correct answer")
    print(verify_answer(correct_answer, source))

    print("\nTEST 2: Incorrect answer")
    print(verify_answer(incorrect_answer, source))
