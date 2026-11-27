# Private LLM Platform – AI Assistant Prototypes

## Project Overview

This project contains two AI-powered prototypes:

1. **NEET.info – College Information Assistant**
2. **HIRRX – Automated Doctor Resume Matching System**

The objective is to demonstrate document retrieval, semantic search, information extraction, AI-based matching, fairness evaluation, and automated testing.

Both prototypes use synthetic demonstration data and generate evaluation reports in JSON format.

---

## 1. NEET.info – College Information Assistant

### Features

- Loads college-related documents from JSON.
- Uses BM25 for keyword-based retrieval.
- Uses Sentence Transformers for semantic search.
- Combines retrieval results using Reciprocal Rank Fusion (RRF).
- Supports metadata filtering by college, academic session, and document type.
- Includes numeric answer validation.
- Provides source citations for supported answers.
- Refuses questions when the requested information is unavailable.
- Supports English and Romanized Hindi and Bengali questions.

### Technologies

- Python
- Sentence Transformers
- BM25
- NumPy
- Pytest

### Evaluation Dataset

- 25 synthetic source documents.
- 40 evaluation questions.
- 32 answerable questions.
- 8 unanswerable questions.
- Includes Romanized Hindi and Bengali questions.

### Latest Evaluation Results

| Metric | Result |
|---|---:|
| Recall@5 | 1.0000 |
| MRR | 0.9766 |
| Citation Precision | 100% |
| Numeric Faithfulness | 100% |
| Refusal Accuracy | 100% |

Detailed results are saved in:

- `neet_assistant/evaluation/evaluation_results.json`
- `neet_assistant/evaluation/evaluation_report.json`

---

## 2. HIRRX – Automated Doctor Resume Matching

### Features

- Extracts text from PDF and DOCX resumes.
- Extracts candidate information, including names, email addresses, phone numbers, experience, and medical skills.
- Uses semantic similarity for skill matching.
- Calculates skill and experience scores.
- Checks mandatory medical qualifications.
- Generates eligibility status.
- Ranks candidates against multiple job descriptions.
- Includes fairness evaluation across candidate groups.
- Tests whether maternity or caregiving gaps negatively affect candidate matching.
- Saves matching and fairness results in JSON format.

### Eligibility Status

- `ELIGIBLE_FOR_REVIEW`: Mandatory qualifications were found in the extracted resume.
- `REVIEW_REQUIRED`: One or more mandatory qualifications were not found.

These statuses support human review and do not represent independently verified credentials or automatic hiring decisions.

### Evaluation Dataset

- 30 synthetic resumes.
- 5 job descriptions.
- 150 candidate-job comparisons.

### Fairness Evaluation

The latest evaluation reported the following selection-rate ratios:

| Job | Selection-rate ratio | Result |
|---|---:|---|
| General Physician | 1.0000 | No threshold alert |
| Cardiologist | 1.0000 | No threshold alert |
| Pediatrician | 1.0000 | No threshold alert |
| Emergency Medicine Physician | 0.6667 | Investigation required |
| General Medicine Specialist | 1.0000 | No threshold alert |

The Emergency Medicine Physician result indicates a selection-rate difference that requires further investigation.

These results are investigation signals, not proof of fairness or discrimination. They do not establish legal compliance.

### Technologies

- Python
- Sentence Transformers
- NumPy
- PyPDF
- python-docx
- Pytest

### Main Files

- `hirrx_match/resume_parser.py`
- `hirrx_match/resume_matcher.py`
- `hirrx_match/job_requirements.json`
- `hirrx_match/parsed_resumes.json`
- `hirrx_match/matching_results.json`
- `hirrx_match/tests/test_resume_matcher.py`

Evaluation reports:

- `hirrx_match/evaluation/evaluation_results.json`
- `hirrx_match/evaluation/fairness_report.json`

---

## 3. Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd private-llm-platform
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Running the Complete Project

The project includes a single-command execution runner.

Run:

```bash
python main.py
```

This automatically executes:

1. NEET.info evaluation.
2. HIRRX resume matching and fairness evaluation.
3. Automated test suite.

The runner stops if any stage fails and reports the failure.

The first execution may download the Sentence Transformers model. An internet connection may be required for this initial download.

---

## 5. Running Individual Evaluations and Tests

### NEET.info Evaluation

```bash
python -m neet_assistant.evaluation.run_neet_evaluation
```

### HIRRX Evaluation

```bash
python -m hirrx_match.evaluation.run_evaluation
```

### Automated Tests

```bash
python -m pytest -q
```

### Latest Recorded Test Results

| Component | Tests Passed |
|---|---:|
| Complete automated test suite | 21 |
| Total | 21 |

The maternity-leave fairness test was also run separately and passed:

`test_maternity_leave_does_not_reduce_matching_score`

---

## 6. Limitations and Future Improvements

- Expand the evaluation dataset with more realistic synthetic documents and resumes.
- Add OCR support for scanned PDF resumes.
- Improve medical qualification and experience validation.
- Expand retrieval evaluation using Recall@K, MRR, and additional ranking metrics.
- Evaluate resume matching against manually labelled examples.
- Investigate job-specific fairness differences.
- Add privacy controls and secure handling of candidate information.
- Improve model deployment, performance monitoring, and scalability.

---

## 7. Important Notes

- The included college documents, resumes, and job descriptions are synthetic demonstration data.
- Matching scores and eligibility statuses are prototype outputs.
- Resume matching must not be used as independent medical credential verification or as a final recruitment decision.
- Fairness evaluation results require further investigation and must not be interpreted as proof of fairness.
- Evaluation metrics reflect the current prototype datasets and do not guarantee production performance.

---

## 8. Implementation Status

### What is implemented

- BM25 and semantic retrieval with Reciprocal Rank Fusion.
- Metadata filtering, citations, and numeric validation.
- Resume parsing, skill matching, eligibility checks, and candidate ranking.
- Synthetic fairness evaluation.
- Automated tests, including the maternity-leave score protection test.
- JSON evaluation reports.

### What is stubbed or limited

- Evaluation datasets are synthetic, not real college records or candidate resumes.
- Resume extraction and qualification checks are prototype-level and require human verification.
- No production database, authentication, or deployment is included.

### What I would improve with two more weeks

- Test with larger, independently labelled datasets.
- Improve OCR and resume extraction.
- Investigate fairness differences with additional experiments.
- Add stronger validation, privacy controls, and deployment monitoring.

---

## Project Status

Both NEET.info and HIRRX core prototypes have been implemented and evaluated.

The project includes a single-command runner:

```bash
python main.py
```

The latest recorded complete test-suite result is **21 passed**.

All evaluation results are based on the included synthetic demonstration datasets. Production use would require additional validation and testing.