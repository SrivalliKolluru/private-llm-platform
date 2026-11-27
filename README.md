# Private LLM Platform – AI Developer Assignment

## 1. Project Overview

This repository contains two AI-powered prototypes:

- **NEET.info – College Information Assistant:** Answers college-related questions using document retrieval, semantic search, citations, and numeric validation.
- **HIRRX – Doctor Resume Matching:** Extracts resume information, checks medical qualifications, calculates matching scores, and ranks candidates against job descriptions.

## 2. Technologies Used

Python, Sentence Transformers, BM25, NumPy, PyPDF, python-docx, and Pytest.

## 3. Project Structure

- `neet_assistant/` – Document retrieval, answer generation, numeric validation, and evaluation.
- `hirrx_match/` – Resume parsing, matching, evaluation, and fairness reporting.
- `data/` – College information documents.
- `tests/` – Automated tests.
- `reports/` – Evaluation and assignment reports.
- `main.py` – Runs all evaluations and tests.

## 4. Installation and Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 5. Run the Project

Run all evaluations and tests with one command:

```bash
python main.py
```

Run tests separately:

```bash
python -m pytest -q
```

## 6. Evaluation Results

**NEET.info:** Recall@5: 1.0 | MRR: 0.9766 | Citation Precision: 1.0 | Numeric Faithfulness: 1.0 | Refusal Accuracy: 1.0.

**HIRRX:** Evaluated 30 synthetic resumes against 5 job descriptions. One fairness result was flagged for further investigation.

**Automated tests:** 21 tests passed in the latest recorded run.

## 7. Implementation Status and Limitations

**Implemented:** Document retrieval, semantic search, citations, numeric validation, resume parsing, qualification checks, candidate ranking, evaluation reports, and automated tests.

**Limitations:** Evaluation uses synthetic data. Scanned PDF extraction and answer formatting need improvement. Fairness findings require further investigation. Matching scores do not independently verify medical credentials or make final hiring decisions.

## 8. Improvements With Two More Weeks

- Expand synthetic datasets and evaluation coverage.
- Improve resume extraction and answer formatting.
- Investigate fairness differences.
- Strengthen privacy and security controls.
- Improve deployment and performance monitoring.

**Note:** This is a demonstration prototype, not a production-ready decision system.