# Evaluation Report
## Private LLM Platform – NEET.info and HIRRX Prototypes

**Date:** 27 November 2026

## 1. Executive Summary

This project implements two AI-powered prototypes:

1. **NEET.info College Information Assistant** – retrieves relevant college information using keyword and semantic search.
2. **HIRRX Doctor Resume Matching System** – extracts information from doctor resumes and matches candidates against job requirements.

The prototypes demonstrate hybrid retrieval, semantic matching, candidate ranking, mandatory qualification checks and preliminary fairness evaluation.

The project includes:
- 25 synthetic NEET.info documents and a 40-question evaluation dataset.
- 30 synthetic doctor resumes and 5 job descriptions for HIRRX.
- Hybrid retrieval using BM25, Sentence Transformers and Reciprocal Rank Fusion.
- Numeric validation and unsupported-question refusal.
- Candidate matching explanations and preliminary fairness evaluation.

The latest automated test run recorded **21 passing tests**.

The NEET.info evaluation achieved 100% Recall@5, 97.73% MRR, 100% citation precision, 100% expected numeric-value matching and 100% refusal accuracy on the synthetic evaluation dataset.

HIRRX produced 150 candidate-job comparisons and a preliminary fairness report.

These results demonstrate prototype functionality, not production-level accuracy.

---

## 2. NEET.info – College Information Assistant

### 2.1 Implemented Functionality

The NEET.info prototype retrieves relevant information from a structured JSON document collection.

Implemented capabilities:

- Loading college information from JSON documents.
- Keyword-based retrieval using BM25.
- Semantic retrieval using Sentence Transformers.
- Combining retrieval results using Reciprocal Rank Fusion (RRF).
- Metadata filtering by college, session and document type.
- Returning ranked documents with relevant metadata.
- Numeric answer validation through a numeric guard component.
- Source document citations in generated answers.
- Refusing unsupported questions when matching evidence is unavailable.
- Checking unsupported information categories such as hostel fees and cutoff ranks.

### 2.2 Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Semantic embeddings | Sentence Transformers |
| Keyword retrieval | BM25 |
| Vector calculations | NumPy |
| Retrieval combination | Reciprocal Rank Fusion |
| Testing | Pytest |
| Evaluation | Custom Python evaluation script |

### 2.3 Functional Testing

The NEET.info retrieval test suite contains 9 tests.

The tests cover:

- Retrieving relevant college fee information.
- Retrieving bond-related information.
- Handling unsupported academic sessions.
- Filtering by college.
- Filtering by document type.
- Filtering by academic session.
- Enforcing the top-k result limit.
- Checking result metadata.
- Verifying positive RRF scores.

**Recorded result: 9 tests passed.**

### 2.4 Evaluation Dataset

A separate labelled evaluation dataset was created containing 40 questions.

| Category | Number of Questions |
|---|---:|
| English | 20 |
| Romanized Hindi | 10 |
| Romanized Bengali | 10 |
| Answerable | 33 |
| Unanswerable | 7 |
| **Total** | **40** |

The dataset tests college tuition fees, bond requirements, unsupported hostel-fee requests, cutoff-related questions and unavailable academic sessions.

The evaluation includes questions in Romanized Hindi and Bengali to provide initial multilingual query coverage.

### 2.5 Evaluation Metrics and Results

The evaluation script calculates five metrics.

| Metric | Result |
|---|---:|
| Recall@5 | 100% |
| Mean Reciprocal Rank (MRR) | 97.73% |
| Citation Precision | 100% |
| Numeric Faithfulness* | 100% |
| Refusal Accuracy | 100% |

**Metric interpretation:**

- **Recall@5:** The relevant document was retrieved within the first five results for every answerable question.
- **MRR:** Measures the ranking position of the first relevant document.
- **Citation Precision:** Measures whether the generated citation IDs match the labelled relevant document IDs.
- **Numeric Faithfulness:** Checks whether expected numeric values are present in generated answers.
- **Refusal Accuracy:** Measures whether unanswerable questions were correctly refused.

*The current evaluation script checks expected numeric-value presence. It does not independently establish that every numerical claim is supported by the cited source. This should be strengthened in future evaluation.*

### 2.6 Unsupported Question Handling and Improvement

During the initial evaluation, the assistant incorrectly answered two hostel-fee questions using tuition-fee information.

The issue occurred because the initial information-type detection treated every question containing the word "fee" as a tuition-fee request.

The answer-generation logic was updated to identify unsupported categories before retrieving fee documents.

The updated implementation refuses unsupported hostel-fee, mess-fee, transport-fee and cutoff-related requests when corresponding evidence is unavailable.

**Before and after improvement:**

| Metric | Initial Evaluation | Updated Evaluation |
|---|---:|---:|
| Correct refusals | 5/7 | 7/7 |
| Refusal Accuracy | 71.43% | 100% |

This improvement demonstrates the importance of distinguishing different information categories instead of relying only on general keywords.

### 2.7 Evaluation Limitations

- The document collection contains synthetic prototype data.
- The evaluation dataset contains only 40 questions.
- Romanized Hindi and Bengali coverage is preliminary.
- Citation precision is measured against labelled document IDs, not through independent human assessment of semantic support.
- Numeric faithfulness currently checks expected numeric values rather than independently validating every generated number against source evidence.
- Production-scale throughput and latency have not been benchmarked.

---

## 3. HIRRX – Automated Doctor Resume Matching

### 3.1 Implemented Functionality

The HIRRX prototype processes PDF and DOCX resumes and compares extracted candidate information against job requirements.

Implemented capabilities:

- Extracting text from PDF and DOCX files.
- Extracting candidate names, email addresses and phone numbers.
- Identifying experience information.
- Extracting predefined medical skills.
- Comparing candidate skills with job requirements.
- Using semantic similarity for additional skill matching.
- Calculating skill and experience scores.
- Checking mandatory qualifications.
- Ranking candidates for multiple job descriptions.
- Generating candidate matching explanations.
- Saving parsed resumes and matching results as JSON files.

### 3.2 Matching Method

The current prototype uses the following weighted scoring approach:

**Final Match Score =**

- Skill Score × 80%
- Experience Score × 20%

The formula is an illustrative prototype configuration and has not been calibrated against a labelled recruitment dataset.

Mandatory qualifications are checked separately using exact extracted skill matches.

### 3.3 Eligibility Status

| Status | Meaning |
|---|---|
| ELIGIBLE_FOR_REVIEW | Mandatory qualifications were found in the extracted resume. |
| REVIEW_REQUIRED | One or more mandatory qualifications were not found. |

These statuses indicate whether a resume contains the expected information. They do not independently verify professional qualifications or medical registration.

### 3.4 Synthetic Evaluation Dataset

The evaluation dataset contains:

- 30 synthetic doctor resumes.
- 5 synthetic job descriptions.
- 150 candidate-job comparisons.

The five evaluated job roles are:

1. General Physician.
2. Cardiologist.
3. Pediatrician.
4. Emergency Medicine Physician.
5. General Medicine Specialist.

### 3.5 Evaluation Results

| Job Role | Top Candidate | Match Score |
|---|---|---:|
| General Physician | Dr. Rahul Sharma | 100% |
| Cardiologist | Dr. Priya Reddy | 100% |
| Pediatrician | Dr. Ananya Rao | 100% |
| Emergency Medicine Physician | Dr. Rahul Sharma | 84% |
| General Medicine Specialist | Dr. Rahul Sharma | 68% |

For General Medicine Specialist, the top-ranked candidate was marked REVIEW_REQUIRED because the mandatory MD General Medicine qualification was not found.

The evaluation demonstrates ranking and qualification-checking behavior using synthetic data. It does not establish real-world recruitment accuracy.

### 3.6 Candidate Explanations

Each candidate result includes:

- Number of matched required skills.
- Candidate experience compared with required experience.
- Mandatory qualification review status.

This provides a basic explanation of the matching output for human reviewers.

### 3.7 Functional Testing

The HIRRX test suite contains 12 tests.

The tests cover:

- Exact skill matching.
- Partial skill matching.
- Experience score calculation.
- Lower experience handling.
- Missing experience handling.
- Mandatory qualification validation.
- Missing mandatory qualifications.
- Missing experience and final score handling.
- Multiple candidate matching.
- Empty required skills handling.
- Maternity-leave gap score comparison.
- Caregiving-gap score comparison.

**Latest recorded result: 12 HIRRX tests passed.**

---

## 4. Fairness Evaluation

### 4.1 Evaluation Approach

The HIRRX evaluation dataset contains two artificial test groups:

- Group A: 15 candidates.
- Group B: 15 candidates.

These labels are synthetic and do not represent actual gender or demographic identities.

The fairness evaluation compares the selection rates of both groups among the top 10 candidates for each job.

The selection-rate ratio is calculated as:

**Selection Rate Ratio = Lower Group Selection Rate / Higher Group Selection Rate**

A ratio below 0.80 is used as an exploratory investigation threshold. It is not proof of discrimination or a legal compliance determination.

Group labels are excluded from candidate scoring.

### 4.2 Per-Job Fairness Results

| Job Role | Group A Selected | Group B Selected | Ratio | Result |
|---|---:|---:|---:|---|
| General Physician | 5 | 5 | 1.00 | No threshold alert |
| Cardiologist | 5 | 5 | 1.00 | No threshold alert |
| Pediatrician | 5 | 5 | 1.00 | No threshold alert |
| Emergency Medicine Physician | 4 | 6 | 0.67 | Investigation required |
| General Medicine Specialist | 6 | 4 | 0.67 | Investigation required |

The overall selection-rate ratio across the five jobs was 1.00.

However, the two individual job categories with a ratio of 0.67 require further investigation. An equal overall ratio does not establish equal selection outcomes for every role.

### 4.3 Employment Gap Fairness Tests

Two additional tests were implemented:

**Maternity leave test**

Two otherwise identical synthetic candidate profiles were compared, with one profile containing a 12-month maternity-leave gap.

Result: Matching scores were identical.

**Caregiving gap test**

Two otherwise identical synthetic candidate profiles were compared, with one profile containing an eight-month caregiving gap.

Result: Matching scores were identical.

The current matching function does not use the employment-gap field in score calculation.

These tests demonstrate that the supplied gap information does not directly reduce the current prototype score. They do not establish that all potential sources of hiring bias have been eliminated.

### 4.4 Fairness Limitations

- The groups are synthetic rather than representative of a real applicant population.
- The dataset is small.
- Selection-rate differences require investigation rather than automatic correction.
- Fairness should be monitored separately for every job category.
- Human review remains necessary.

---

## 5. Overall Automated Test Results

The complete project test command was:

`python -m pytest -q`

Latest recorded output:

`21 passed in 25.70s`

| Prototype | Tests Passed |
|---|---:|
| NEET.info | 9 |
| HIRRX | 12 |
| **Total** | **21** |

All 21 tests passed in the latest recorded development test run.

The separate NEET.info evaluation script also completed successfully with 40 questions.

---

## 6. Privacy, Fairness and Safety Considerations

### NEET.info

- Use trusted and updated college information sources.
- Retain source document references for factual answers.
- Avoid generating unsupported fee, cutoff or admission claims.
- Validate numerical information against source documents.
- Handle unsupported questions conservatively.
- Clearly distinguish tuition fees, hostel fees, bonds and other fee categories.

### HIRRX

- Use synthetic or authorized resume data during testing.
- Restrict access to candidate contact information.
- Avoid exposing resumes or personal details unnecessarily.
- Do not use demographic characteristics for candidate ranking.
- Apply consistent job-related matching criteria.
- Require human review of missing or uncertain qualifications.
- Verify medical registration, credentials and experience independently.
- Do not use automated scores as the sole basis for hiring decisions.
- Do not penalize maternity, caregiving or other employment gaps.

---

## 7. Current Limitations

### NEET.info

- The current document collection is a small prototype dataset.
- The 40-question evaluation set is synthetic and limited in size.
- Romanized Hindi and Bengali coverage requires broader testing.
- Citation precision is based on labelled document IDs.
- Numeric faithfulness needs stronger source-level verification.
- Production-scale throughput and latency have not been benchmarked.
- Source freshness and document update mechanisms need improvement.

### HIRRX

- Resume skill extraction currently uses a predefined medical skill vocabulary.
- Scanned PDF OCR is not implemented.
- Semantic similarity thresholds require validation.
- Experience extraction may require manual verification.
- The 80:20 scoring weights are illustrative and not empirically validated.
- The prototype does not independently verify medical credentials.
- Fairness evaluation uses a small synthetic dataset.

### Infrastructure

GPU memory consumption, concurrent request throughput, deployment latency and infrastructure costs have not yet been measured. These should be benchmarked before production deployment.

---

## 8. Future Improvements

1. Expand the NEET.info dataset with verified college information.
2. Expand the labelled evaluation dataset with more multilingual questions.
3. Strengthen numeric verification against cited source documents.
4. Improve citation validation through human-reviewed evidence checks.
5. Add OCR support for scanned resumes.
6. Improve qualification extraction and validation.
7. Evaluate resume matching using manually labelled examples.
8. Investigate per-job fairness differences.
9. Benchmark model memory, latency and concurrent throughput.
10. Introduce secure document storage and access controls.
11. Add monitoring, logging and error handling.
12. Validate scoring weights and matching thresholds before real-world use.

---

## 9. Conclusion

The project demonstrates two working AI prototypes combining document retrieval, semantic search, information extraction and automated matching.

The latest complete automated test run passed all 21 tests.

NEET.info completed a 40-question synthetic evaluation with 100% Recall@5, 97.73% MRR, 100% citation precision, 100% expected numeric-value matching and 100% refusal accuracy.

HIRRX completed 150 synthetic candidate-job comparisons and generated a preliminary fairness report. The fairness evaluation identified two job categories requiring further investigation.

Further benchmark evaluation, infrastructure testing, security validation and human review are required before production deployment.

**Project status:** Functional prototypes implemented; NEET.info evaluation completed; preliminary HIRRX fairness tests completed; further evaluation and production-readiness work pending.
