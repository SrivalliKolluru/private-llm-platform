# AI Developer Case Assignment
## Private LLM Platform on One GPU
**CGPRR Group | NEET.info | Hirrx | WeAI Labs**

---

# Part A – Understanding the Situation and Proposed Solution

## A1. Business Situation

CGPRR Group plans to launch two AI-powered products by 15 March 2027 using one workstation with an NVIDIA RTX 6000 GPU containing 48 GB VRAM.

The two products are:

**1. NEET.info Counsellor Assist**

An AI-powered counselling assistant that answers questions from students and families about NEET cut-offs, seat matrices, fee structures, bonds and counselling rules.

Its most important requirement is accuracy. Every factual number must be supported by an official document citation. If the required information is unavailable or uncertain, the system must refuse to provide an unsupported answer.

**2. Hirrx Match**

An AI-powered healthcare recruitment platform that matches doctors, nurses and medical faculty with hospital and medical-college job descriptions.

It must rank candidates based on relevant qualifications, experience and skills, provide understandable explanations and avoid unfairly penalising candidates for maternity, illness or caregiving-related employment gaps.

## A2. Key Business and Technical Requirements

The proposed platform must satisfy the following requirements:

1. **Data privacy:** Student, family, doctor and hospital information must remain within the organisation's infrastructure.
2. **Accuracy:** NEET.info must not generate unsupported fee, bond or admission figures.
3. **Performance:** Counselling traffic must be handled during peak result-day demand.
4. **Scalability:** The system must process the existing Hirrx resume backlog and new resumes.
5. **Fairness:** Resume ranking must be explainable and must not penalise protected or irrelevant personal circumstances.
6. **Cost control:** The solution must operate within a practical budget and justify any additional GPU purchase.
7. **Auditability:** Documents, model outputs, rankings and important system decisions must be traceable.

## A3. Proposed Overall Architecture

I recommend a shared private AI platform with two separate application services.

**NEET.info architecture**

Official documents → Document extraction and OCR → Cleaning and metadata tagging → Hybrid retrieval → Session and state filtering → Grounded answer generation → Numeric validation → Citation validation → Response to user.

**Hirrx architecture**

Resume upload → PDF/DOCX parsing and OCR → Structured candidate extraction → Embedding generation → Job matching → Eligibility rules → Cross-encoder re-ranking → Fairness checks → Candidate ranking and explanations.

A common infrastructure layer will provide model serving, monitoring, access control, logging and GPU scheduling.

The applications should use separate data stores and access permissions. NEET.info documents should be versioned by counselling session, while Hirrx candidate data should be handled using appropriate privacy and retention controls.

## A4. Overall Recommendation

I recommend starting with the existing RTX 6000 48 GB GPU and using a 4-bit Model L for NEET.info, subject to load and quality testing.

For Hirrx, I recommend a smaller embedding model, structured matching rules and a cross-encoder for shortlisted candidates. Resume processing should run primarily overnight, while live counselling requests receive higher GPU scheduling priority.

The second GPU should be considered only when measured performance demonstrates that the optimised single-GPU system cannot meet the required service targets.

---

# Part B – Systems Arithmetic: Will One GPU Do It?

## B1. KV Cache Memory and Concurrent Chat Capacity

### Assumptions

- GPU memory: 48 GB.
- Runtime overhead: 10% of GPU memory = 4.8 GB.
- Sequence length: 3,500 tokens.
- Model weights: 4-bit quantisation.
- KV cache: 16-bit and 8-bit.
- Memory calculations use decimal GB (1 GB = 1,000,000,000 bytes).

### Formula

KV cache per token:

2 × Layers × KV Heads × Head Dimension × Bytes per value.

KV cache per sequence:

KV cache per token × Sequence length.

Concurrent sequences:

Available KV memory ÷ KV cache per sequence, rounded down.

### Model L

Given:

- Layers: 64.
- KV heads: 8.
- Head dimension: 128.
- 4-bit model weights: 19 GB.

**16-bit KV cache**

2 × 64 × 8 × 128 × 2 = 262,144 bytes/token.

For 3,500 tokens:

262,144 × 3,500 = 917,504,000 bytes.

= 0.917504 GB.

**8-bit KV cache**

917,504,000 ÷ 2 = 458,752,000 bytes.

= 0.458752 GB.

**Available KV memory**

48 − 19 − 4.8 = 24.2 GB.

**Concurrent sequences**

- 16-bit: floor(24.2 ÷ 0.917504) = 26 sequences.
- 8-bit: floor(24.2 ÷ 0.458752) = 52 sequences.

### Model XL

Given:

- Layers: 80.
- KV heads: 8.
- Head dimension: 128.
- 4-bit model weights: 40.5 GB.

**16-bit KV cache**

2 × 80 × 8 × 128 × 2 = 327,680 bytes/token.

For 3,500 tokens:

327,680 × 3,500 = 1,146,880,000 bytes.

= 1.14688 GB.

**8-bit KV cache**

1,146,880,000 ÷ 2 = 573,440,000 bytes.

= 0.573440 GB.

**Available KV memory**

48 − 40.5 − 4.8 = 2.7 GB.

**Concurrent sequences**

- 16-bit: floor(2.7 ÷ 1.14688) = 2 sequences.
- 8-bit: floor(2.7 ÷ 0.57344) = 4 sequences.

### B1 Summary

| Model | KV precision | Cache per sequence | Available KV memory | Concurrent sequences |
|---|---|---:|---:|---:|
| Model L | 16-bit | 0.917504 GB | 24.2 GB | 26 |
| Model L | 8-bit | 0.458752 GB | 24.2 GB | 52 |
| Model XL | 16-bit | 1.14688 GB | 2.7 GB | 2 |
| Model XL | 8-bit | 0.57344 GB | 2.7 GB | 4 |

These are theoretical memory-based estimates. Actual capacity can be lower due to activations, CUDA graphs, memory fragmentation and other runtime requirements.

**What changes with a hypothetical 96 GB GPU?**

Assuming runtime overhead remains 10% of total GPU memory:

- Available KV memory for Model L = 96 − 9.6 − 19 = 67.4 GB.
- Model L: 73 sequences at 16-bit KV or 146 at 8-bit KV.
- Available KV memory for Model XL = 96 − 9.6 − 40.5 = 45.9 GB.
- Model XL: 40 sequences at 16-bit KV or 80 at 8-bit KV.

A single 96 GB GPU provides more memory headroom. However, two 48 GB GPUs do not automatically behave like one 96 GB GPU. Multi-GPU model parallelism or workload distribution must be configured and tested.

## B2. Result-Day Traffic and Token Throughput

### Given information

- Result-day traffic: 60,000 chats/day.
- Peak traffic: 70% between 7 PM and 11 PM IST.
- Peak duration: 4 hours.
- Turns per chat: 6.
- Prompt tokens per request: 3,200.
- Output tokens per request: 280.
- Queue allowance: 5% of chats during the worst hour.

### Calculation

**1. Chats during the four-hour peak**

60,000 × 70% = 42,000 chats.

**2. Average chats per peak hour**

42,000 ÷ 4 = 10,500 chats/hour.

**3. Requests per hour**

10,500 × 6 = 63,000 requests/hour.

**4. Incoming requests per second**

63,000 ÷ 3,600 = 17.5 requests/second.

**5. Input tokens per second**

17.5 × 3,200 = 56,000 input tokens/second.

**6. Output tokens per second**

17.5 × 280 = 4,900 output tokens/second.

### Queue-adjusted demand

The assignment permits 5% of chats to be queued.

- Chats queued: 10,500 × 5% = 525 chats/hour.
- Chats served without queue: 10,500 × 95% = 9,975 chats/hour.
- Requests served without queue: 9,975 × 6 = 59,850 requests/hour.
- Immediate-service request rate: 59,850 ÷ 3,600 = 16.625 requests/second.
- Immediate-service input throughput: 16.625 × 3,200 = 53,200 tokens/second.
- Immediate-service output throughput: 16.625 × 280 = 4,655 tokens/second.

### B2 Summary

| Metric | Total incoming demand | 95% immediate-service demand |
|---|---:|---:|
| Chats/hour | 10,500 | 9,975 |
| Requests/second | 17.5 | 16.625 |
| Input tokens/second | 56,000 | 53,200 |
| Output tokens/second | 4,900 | 4,655 |
| Chats queued/hour | — | 525 |

**Assumption:** Traffic is distributed evenly across the four-hour peak. Therefore, 10,500 chats/hour is an average peak-hour estimate, not a measured instantaneous worst-hour burst. The actual worst hour could be higher.

### Why single-stream decode speed is not enough

Model L has a measured single-stream decode speed of 36 output tokens/second.

This is the speed for one active sequence, not the total throughput of a GPU serving many concurrent users.

**Continuous batching:** It allows the GPU to process multiple active requests together. This improves GPU utilisation and aggregate throughput, although it does not guarantee that each individual response will be faster.

**Prefix caching:** It reuses common prompt prefixes, such as system instructions and repeated context. This reduces repeated prefill computation and can improve time-to-first-token.

Both techniques can improve serving efficiency, but their actual benefits must be measured under realistic concurrent traffic.

### Can Model L meet the p95 targets?

The assignment specifies:

- p95 time-to-first-token: below 2.5 seconds.
- p95 full-answer latency: below 9 seconds.

At 36 tokens/second, generating 280 output tokens takes:

280 ÷ 36 = 7.78 seconds.

This leaves approximately 1.22 seconds for the remaining work if the total response time must remain below 9 seconds.

This is a concerning constraint because prompt processing, retrieval and other overhead also consume time. However, the supplied single-stream benchmark alone cannot establish the actual p95 latency under continuous batching.

**My assessment:** Model L may not reliably meet the 9-second target at the projected result-day traffic on one GPU. Continuous batching and prefix caching may improve throughput, but a production decision requires a representative load test.

I would measure:

- p95 time-to-first-token.
- p95 full-answer latency.
- Requests and tokens processed per second.
- Queue time and queue depth.
- GPU memory and utilisation.
- Performance across English, Hindi and Bengali queries.

**Least-certain assumption:** Actual aggregate prefill and decode throughput under continuous batching. The assignment does not provide these measurements.

### Queue and capacity strategy

I would prioritise live NEET.info requests during the evening peak and schedule Hirrx batch processing overnight.

If the chat queue or p95 latency exceeds the service target, background resume-processing jobs should be paused first. Requests can be queued with a visible estimated waiting time rather than allowing the system to fail or return unreliable answers.

## B3. Can 2,40,000 Resumes Be Ranked Overnight?

### Given information

- Existing resume backlog: 2,40,000.
- Open jobs: 3,500.
- New resumes: 4,000 per week.
- Scanned resumes: 30%.
- Average parsed resume length: 1,900 tokens.
- Job description length: 700 tokens.
- Overnight processing window: 11 PM to 7 AM = 8 hours.

### Proposed processing architecture

I would use a multi-stage pipeline instead of running a large LLM separately for every resume-job pair.

1. Extract text and structured information from PDF and DOCX resumes.
2. Use OCR for scanned resumes.
3. Extract skills, qualifications, experience and relevant employment history.
4. Generate one embedding per resume and one per job description.
5. Apply eligibility rules and vector similarity to retrieve suitable candidates.
6. Re-rank the top 20 candidates for each job using a cross-encoder.
7. Generate explanations using deterministic templates based on matching skills, qualifications and experience.

This reduces unnecessary LLM inference and makes the results more explainable.

### GPU workload estimation

The assignment does not provide actual embedding throughput, cross-encoder speed or average OCR time. The following are explicit planning assumptions for estimating feasibility. They must be validated through a pilot.

**1. Resume parsing and OCR**

- Total resumes: 240,000.
- Scanned resumes: 240,000 × 30% = 72,000.
- Digitally readable resumes: 240,000 − 72,000 = 168,000.

I would run parsing and OCR primarily on CPU workers, in parallel with other preparation tasks.

The actual CPU processing time depends on PDF page counts, image quality and OCR performance. It cannot be calculated exactly from the supplied information.

**2. Resume embeddings**

Total resume tokens:

240,000 × 1,900 = 456,000,000 tokens.

Assumed embedding throughput: 25,000 tokens/second.

GPU time:

456,000,000 ÷ 25,000 = 18,240 seconds.

18,240 ÷ 3,600 = 5.07 GPU-hours.

**3. Job embeddings**

Total job-description tokens:

3,500 × 700 = 2,450,000 tokens.

At the assumed 25,000 tokens/second:

2,450,000 ÷ 25,000 = 98 seconds.

Approximately 0.03 GPU-hours.

**4. Cross-encoder re-ranking**

Retrieve the top 20 candidates per job.

3,500 × 20 = 70,000 resume-job pairs.

Assumed cross-encoder throughput: 100 pairs/second.

70,000 ÷ 100 = 700 seconds.

700 ÷ 3,600 = 0.19 GPU-hours.

This estimate depends on the selected cross-encoder, input length and batching configuration.

**5. LLM explanation step**

I would not run an LLM for all 70,000 candidate-job pairs.

Instead, I would use deterministic templates to generate two-line explanations from the matching results. This avoids unnecessary inference and makes explanations easier to audit.

### Estimated GPU-hours

| Processing stage | Estimated GPU-hours |
|---|---:|
| Resume embeddings | 5.07 |
| Job embeddings | 0.03 |
| Cross-encoder re-ranking | 0.19 |
| Subtotal | 5.29 |
| 20% allowance for overhead | 1.06 |
| **Total** | **6.35 hours** |

The estimated GPU time fits within the eight-hour window, leaving approximately 1.65 hours of buffer.

OCR and document parsing are assumed to run on CPU workers in parallel. Their completion time is not included in GPU-hours and must be benchmarked separately.

### New weekly resumes

4,000 new resumes × 1,900 tokens = 7,600,000 tokens per week.

At 25,000 tokens/second:

7,600,000 ÷ 25,000 = 304 seconds.

This is approximately 0.085 GPU-hours per week for resume embeddings.

New resumes should be processed incrementally instead of waiting for another full backlog run.

### Proposed overnight schedule

| Time | Activity |
|---|---|
| 11:00 PM – 11:30 PM | Validate input files and prepare batches |
| 11:30 PM – 5:00 AM | Generate resume and job embeddings |
| 5:00 AM – 5:30 AM | Retrieve candidates and apply eligibility filters |
| 5:30 AM – 6:00 AM | Cross-encoder re-ranking |
| 6:00 AM – 6:30 AM | Generate explanations and save results |
| 6:30 AM – 7:00 AM | Validate results and retry failed records |

This is a proposed schedule based on the assumed throughput. Actual stage durations must be measured before promising the overnight service-level target.

**Recommendation:** One GPU may be sufficient for the backlog if the assumed embedding and re-ranking speeds are achieved, OCR runs separately on CPU, and large LLM inference is avoided. I would first run a representative 10,000-resume pilot and extrapolate the measured throughput.

## B4. Model, Quantisation and Second-GPU Decision

### Recommended model

I recommend Model L with 4-bit weight quantisation as the primary NEET.info answer model.

Reasons:

- Model L has an internal quality score of 81%.
- Its 4-bit weight footprint is 19 GB.
- It provides a better quality score than Model M and Model S.
- It leaves more GPU memory for KV cache and concurrent requests than Model XL.

For Hirrx, I recommend a smaller embedding model, structured extraction, rule-based eligibility checks and a cross-encoder for shortlisted candidates.

### Model comparison

| Model | 4-bit weights | Single-stream decode | Internal quality |
|---|---:|---:|---:|
| Model S | 5.2 GB | 118 tokens/s | 61% |
| Model M | 8.9 GB | 74 tokens/s | 72% |
| Model L | 19 GB | 36 tokens/s | 81% |
| Model XL | 40.5 GB | 15 tokens/s | 84% |

Model L gives up 3 percentage points of internal quality compared with Model XL, but offers higher single-stream decode speed and substantially more memory headroom.

Compared with Model M, Model L improves the internal quality score by 9 percentage points, but requires more memory and has lower single-stream decode speed.

### Quantisation choice

I recommend 4-bit weights for Model L.

The 8-bit Model L weights require 34.5 GB instead of 19 GB. This reduces the memory available for KV cache and concurrent users.

For KV cache, I would initially benchmark 16-bit precision for quality and stability, then test 8-bit precision to determine whether it improves concurrency without unacceptable quality loss.

### Quality and safety controls

- Use official, session-specific sources for counselling answers.
- Require document citations for factual numbers.
- Block numeric answers that cannot be verified against cited sources.
- Refuse questions that cannot be answered from available documents.
- Keep Hirrx eligibility checks rule-based and explainable.
- Evaluate language performance separately for English, Hindi and Bengali.
- Monitor ranking quality and fairness.

### Second-GPU decision

I would not request a second GPU simply because the workload is large. I would request it only when measured results show that one GPU cannot meet the business requirements.

The triggers would be:

1. Model L fails the p95 TTFT target of 2.5 seconds or full-answer target of 9 seconds during representative load testing.
2. The system cannot sustain the required immediate-service demand of approximately 16.625 requests/second while keeping queued chats within the 5% allowance.
3. The Hirrx backlog repeatedly exceeds the eight-hour overnight processing window despite optimisation.
4. Both products need simultaneous GPU capacity and workload scheduling cannot meet their service targets.

Before purchasing, I would benchmark a second-GPU configuration and confirm that the serving software can distribute workloads effectively. Two GPUs do not automatically combine their memory into one shared 96 GB pool.

### Final B4 Recommendation

Start with the existing RTX 6000 48 GB GPU and Model L at 4-bit for NEET.info. Use hybrid retrieval, a smaller embedding model and rule-based Hirrx matching with cross-encoder re-ranking.

Schedule Hirrx processing overnight and prioritise live counselling requests during the evening peak.

Approve a second GPU only if load testing and production measurements show that the optimised single-GPU system cannot meet the required service targets.

---

# Part C – Retrieval and Evaluation That a Regulator Could Audit

## C1. Official Document Processing Pipeline

NEET.info answers questions about fees, bonds, cut-offs, seat matrices and counselling rules. Incorrect information can cause financial loss and serious confusion for students and families.

Therefore, I would build an official-document retrieval pipeline with version control, metadata filtering, source validation and audit logs.

### 1. Official source collection

The system should collect documents only from approved official sources, such as:

- Medical Counselling Committee (MCC) notices.
- National Medical Commission (NMC) seat matrices and relevant notifications.
- State counselling authority notices.
- State government fee gazettes.
- Official college prospectuses.

Each document should have a source URL, issuing authority, publication date, retrieval date and document identifier.

### 2. Document extraction

The pipeline should support:

- PDF text extraction.
- DOCX and HTML extraction where required.
- OCR for scanned PDF pages.
- Table extraction for fee structures and seat matrices.
- Cleaning of headers, footers, page numbers and repeated text.

For scanned documents, OCR output should be checked against the original page image, especially for fee amounts, dates, seat counts and bond values.

### 3. Document versioning

Each document should have metadata such as:

| Field | Purpose |
|---|---|
| document_id | Unique document identifier |
| issuing_authority | MCC, state authority or college |
| state | Applicable state |
| college | Applicable college |
| session_year | 2025-26 or 2026-27 |
| quota | Applicable counselling quota |
| document_type | Fee, bond, seat matrix or notice |
| publication_date | Date issued |
| effective_from | Date validity starts |
| effective_to | Date validity ends, if known |
| version | Document version |
| status | Active, superseded or archived |
| source_url | Original official source |

Documents from different counselling sessions must never be mixed without an explicit reason.

For example, a 2025-26 fee notice must not answer a 2026-27 fee question unless the official source explicitly confirms that the amount remains valid.

### 4. Chunking strategy

I would use different chunking methods for normal text and structured tables.

**Normal text:**

- Split into meaningful sections and paragraphs.
- Keep headings with their corresponding content.
- Use approximately 400–600 tokens per chunk with a small overlap where appropriate.

**Tables:**

- Preserve row and column relationships.
- Include college name, session, quota and table heading in each relevant chunk.
- Keep fee amounts and their descriptions together.
- Avoid separating a numeric value from its corresponding college or fee category.

For example, a fee table should be stored in a structured form that clearly connects the college, session year, quota, fee type and amount.

### 5. Metadata filtering

Before retrieval, apply filters based on the user's question.

Examples:

- State = Haryana.
- College = ABC Medical College.
- Session = 2026-27.
- Document type = Bond.
- Quota = Applicable quota.

These filters prevent irrelevant documents from other states, colleges or sessions from being retrieved.

### 6. Retiring superseded documents

When a new official notice replaces an older one:

1. Download and verify the new notice.
2. Record its publication date and effective period.
3. Link it to the previous document version.
4. Mark the previous version as superseded.
5. Remove the old version from active retrieval.
6. Preserve the old version in an audit archive.
7. Rebuild or update the affected search index.

Historical questions may still retrieve archived documents when the user explicitly asks about an earlier session.

### 7. Preventing Incident 1

In Incident 1, a Haryana bond amount was confused with an amount from another state's notice.

To prevent this:

- Apply state and college filters before retrieval.
- Use session-year and document-type filters.
- Keep each numeric value connected to its source document and table row.
- Verify that citations support the exact figure.
- Block answers when multiple conflicting official sources remain unresolved.
- Never allow a model to combine numbers from unrelated documents.

The final answer should identify the relevant college, state, session and source before stating the bond amount.

## C2. Handling Hindi and Bengali Typed in Roman Script

The case data indicates that users may type Hindi or Bengali using English letters. For example:

- Hindi: "ABC college ka 2026-27 fees kitna hai?"
- Bengali: "ABC college er 2026-27 fee koto?"

A normal English-only retrieval system may fail to identify these questions correctly.

I recommend combining multilingual retrieval, query normalisation and hybrid search.

### Approach 1: Transliteration before retrieval

Convert Romanised Hindi or Bengali into the corresponding native script before searching.

For example:

"fees kitna hai" can be normalised to "फीस कितना है".

"fee koto" can be normalised to "ফি কত".

**Advantages:**

- Can improve matching with documents and queries in native scripts.
- Helps normalise commonly used words.
- Can improve recall when the document collection contains regional-language text.

**Limitations:**

- Romanised spelling is inconsistent.
- The same Romanised word can have different meanings.
- Transliteration may introduce errors.

**Expected effect:** Potential improvement in recall@5 for Romanised questions, with additional processing latency. The actual improvement must be measured.

### Approach 2: Multilingual embeddings

Use a multilingual embedding model that supports English, Hindi and Bengali.

The system converts both the query and document chunks into vector representations. Semantically similar queries can retrieve relevant documents even when the wording differs.

**Advantages:**

- Handles different languages more effectively.
- Supports semantic matching rather than exact word matching.
- Reduces dependence on exact spelling.

**Limitations:**

- Embedding models may still struggle with informal Romanised spellings.
- Domain-specific words and college names need special handling.

**Expected effect:** Better semantic retrieval and potentially higher recall@5 across multiple languages, with additional embedding and search computation.

### Approach 3: Hybrid BM25 and dense retrieval with fusion and re-ranking

BM25 retrieves documents using keyword matching, while dense retrieval uses semantic similarity.

The two ranked lists can be combined using Reciprocal Rank Fusion (RRF), followed by a cross-encoder re-ranker.

**Advantages:**

- BM25 handles exact names, numbers and keywords.
- Dense retrieval handles semantic variations.
- Fusion combines the strengths of both.
- Re-ranking improves the order of the most relevant documents.

**Limitations:**

- More computation than keyword search alone.
- Requires careful evaluation and tuning.
- Incorrect metadata can still produce incorrect results.

**Expected effect:** Better recall@5 and ranking quality, especially when combined with multilingual embeddings.

### Approach 4: Query rewriting

A lightweight language-processing component can identify the user's intent, normalise spelling and rewrite the query into a clearer search form.

For example:

Original: "ABC college ka bond kitna hai?"

Rewritten: "What is the bond amount for ABC Medical College for the selected counselling session?"

**Advantages:**

- Helps standardise informal questions.
- Improves entity and intent identification.
- Can improve retrieval for mixed-language queries.

**Limitations:**

- Rewriting can change the meaning if not validated.
- Adds latency.
- The rewritten query must never introduce new factual information.

### Recommended approach

I recommend a hybrid approach:

1. Detect the input language and script.
2. Normalise common Romanised Hindi and Bengali expressions.
3. Preserve college names, numbers and session years.
4. Use multilingual embeddings and BM25 retrieval.
5. Combine rankings using RRF.
6. Apply metadata filters.
7. Re-rank the most relevant chunks.
8. Validate the answer against official sources.

I would measure recall@5, MRR and p95 latency separately for English, Romanised Hindi and Romanised Bengali.

The system should not go live merely because overall English retrieval performs well. Regional-language performance must meet the same safety requirements.

## C3. Release Gate and 500-Question Golden Set

The product should not be released based only on a few successful demonstrations. It needs a repeatable evaluation process with measurable thresholds.

### 1. Release-gate metrics

I recommend the following minimum release thresholds. These are proposed engineering acceptance criteria, not values supplied by the assignment.

| Metric | Proposed minimum threshold | Purpose |
|---|---:|---|
| Recall@5 | ≥ 95% overall | Relevant evidence appears in the top five results |
| MRR | ≥ 0.85 | Relevant evidence is ranked near the top |
| nDCG@10 | ≥ 0.85 | Measures ranking quality with relevance grades |
| Citation precision | ≥ 99% | Citations genuinely support the claims |
| Numeric faithfulness | 100% | Every stated number is supported by a cited source |
| Refusal accuracy | ≥ 98% | Correctly refuses questions that cannot be answered |
| p95 TTFT | < 2.5 seconds | First response token appears within the target |
| p95 full-answer latency | < 9 seconds | Complete answer is returned within the target |

These thresholds should also be checked separately for English, Romanised Hindi and Romanised Bengali. An overall score must not hide poor performance in a particular language.

For high-risk fee and bond figures, numeric faithfulness must be 100%. A failure in this metric should block release.

### 2. Building the 500-question golden set in three weeks

I would work with two experienced counsellors to create and review the evaluation set.

**Week 1 – Question collection and classification**

Create approximately 250 initial questions using official counselling documents.

Include:

- College fee questions.
- Bond and service-obligation questions.
- Seat matrix questions.
- Cut-off questions.
- State and quota questions.
- Session-year comparisons.
- Questions with multiple conditions.
- Unanswerable questions.

Include English, Hindi, Bengali and Romanised regional-language questions.

**Week 2 – Expansion and expert review**

Expand the set to 500 questions.

Both counsellors independently verify:

- Whether the question is answerable.
- The correct official document.
- The correct document version.
- The correct expected answer.
- The correct numeric values.
- The relevant citation.

Disagreements should be resolved through joint review.

**Week 3 – Testing and release decision**

Run the complete evaluation against the retrieval and answer-generation pipeline.

Measure recall@5, MRR, nDCG@10, citation precision, numeric faithfulness, refusal accuracy and p95 latency.

Record every failure, identify its root cause and rerun the evaluation after corrections.

The golden set should be version-controlled and should not be used for model tuning without keeping a separate unseen test set.

### 3. Numeric validation

I would implement numeric validation as a separate mandatory step after answer generation.

The process:

1. Retrieve relevant official document chunks.
2. Generate an answer using only those chunks.
3. Extract all numeric values from the generated answer.
4. Identify the cited source chunks.
5. Compare every numeric value with the cited evidence.
6. Check that the number belongs to the correct college, state, session and fee category.
7. Block the answer if a number is unsupported or mismatched.

For example, if a response states that the bond amount is INR 5 lakh but the cited Haryana notice states INR 10 lakh, the response must be blocked.

The system should not simply check whether the same number appears somewhere in the retrieved context. It must verify that the cited document supports that specific claim.

If validation fails, the system should regenerate from verified evidence or refuse to answer.

This is especially important for fee amounts, bond amounts, seat counts and cut-off figures.

### 4. Release decision

The product should go live only after the release thresholds are achieved on an independently reviewed test set.

Any incorrect fee or bond figure, unsupported numeric claim or serious citation mismatch should trigger a no-go decision until the root cause is fixed and the relevant tests pass again.

## C4. Why the Model Should Not Guess When It Is Unsure

I disagree with the suggestion that the model should always provide the closest answer. In NEET counselling, an incorrect fee, bond or seat figure can cause serious financial and academic consequences. A family may rely on the answer when choosing a college, arranging money or deciding whether to accept a seat.

For example, confusing a ₹5 lakh bond with a ₹10 lakh bond could create a ₹5 lakh financial misunderstanding. The family may also lose time, miss an important deadline or make an incorrect counselling decision. NEET.info could face complaints, reputational damage, refund demands and potential legal disputes.

Therefore, the assistant should answer only when the information is supported by the correct official document, college, state and counselling session. If sources conflict or evidence is missing, it should clearly say that the information could not be verified and direct the family to the relevant official authority.

Trust is more valuable than an apparently complete answer. A safe refusal is better than a confident but incorrect answer.

---

# Part D – Hirrx Match: Ranking, Fairness and the Law

## D1. Proposed Ranking Architecture

Hirrx Match should use a structured, explainable ranking architecture. It should evaluate candidates based on job-related qualifications, experience and skills rather than personal circumstances.

### Proposed workflow

Resume upload → Text extraction and OCR → Structured information extraction → Embedding generation → Eligibility checks → Candidate retrieval → Cross-encoder re-ranking → Final scoring → Fairness evaluation → Explanation generation.

### 1. Resume extraction

Extract the following information:

- Candidate name and contact details.
- Medical qualifications and specialisations.
- Years of relevant experience.
- Clinical skills.
- Certifications and registrations.
- Relevant work history.

PDF and DOCX files should be supported. Scanned resumes should pass through OCR before extraction.

### 2. Structured information extraction

Convert resumes into a standard format so candidates can be compared consistently.

Example fields:

- Qualification: MBBS, MD, MS or other relevant qualification.
- Specialisation: Cardiology, Pediatrics, General Medicine, etc.
- Skills: Patient care, diagnosis, ECG, emergency care.
- Experience: Years of relevant clinical experience.
- Eligibility: Required qualifications and registrations.

### 3. Embedding-based matching

Generate embeddings for resumes and job descriptions using a multilingual or domain-appropriate embedding model.

Use semantic similarity to identify candidates whose experience and skills match the job requirements.

### 4. Rule-based eligibility filtering

Mandatory requirements should be checked using deterministic rules.

Examples:

- Required medical qualification.
- Required specialisation.
- Applicable registration requirements.
- Minimum experience.
- Relevant regulatory requirements for the particular position.

A candidate who does not meet a mandatory qualification should not be presented as fully eligible merely because the semantic similarity score is high.

The exact NMC and other applicable professional requirements must be verified for each role with the relevant regulatory sources.

### 5. Cross-encoder re-ranking

Retrieve a shortlist of relevant candidates and use a cross-encoder to compare each candidate's resume against the job description.

This provides more detailed matching than embedding similarity alone.

### 6. Final ranking and explanation

A proposed scoring formula is:

**Final score = 80% Skill and qualification match + 20% Relevant experience score.**

Mandatory eligibility should remain a separate rule-based condition.

The system should generate explanations showing:

- Matching qualifications.
- Relevant clinical skills.
- Relevant years of experience.
- Missing mandatory requirements, if any.

The explanation should be based on actual extracted information rather than invented details.

### Learned versus rule-based components

| Component | Approach | Reason |
|---|---|---|
| Resume extraction | NLP and structured parsing | Converts documents into standard fields |
| Embeddings | Machine learning | Finds semantic similarity |
| Cross-encoder | Machine learning | Improves candidate-job relevance |
| Mandatory eligibility | Rule-based | Ensures consistent qualification checks |
| Final score | Transparent scoring formula | Makes ranking understandable |
| Explanation | Template-based or grounded LLM | Explains the actual matching evidence |
| Fairness monitoring | Statistical analysis | Detects possible ranking disparities |

I recommend combining machine learning with explicit rules because healthcare recruitment requires both relevance and eligibility verification.

## D2. Fairness Diagnosis and Mitigation

### 1. Diagnosing the gender representation gap

The pilot shows:

- Women in the applicant pool: 41%.
- Women in the top-10 selection: 27%.

This indicates that women's representation in the top-10 results is lower than their representation in the applicant pool.

### 2. Diagnosing the college representation gap

The pilot also shows:

- Candidates from 12 top colleges in the applicant pool: 19%.
- Candidates from those colleges in the top-10 results: 58%.

This suggests that the ranking system may favour candidates from a limited group of colleges.

However, these differences alone do not establish discrimination. They require further investigation of qualifications, experience, job requirements and the scoring process.

### 3. Fairness measurement

I would measure the selection-rate ratio.

Selection rate = Selected candidates from a group ÷ Total candidates from that group.

For the gender representation comparison:

- Women's representation in top-10: 27%.
- Women's representation in applicant pool: 41%.
- Representation ratio: 27 ÷ 41 = 0.659.

This means women's representation in the top-10 is approximately 65.9% of their representation in the applicant pool.

For the college comparison:

- Top-college representation in top-10: 58%.
- Top-college representation in applicant pool: 19%.
- Representation ratio: 58 ÷ 19 = 3.05.

This indicates a substantial difference in representation.

I would use a selection-rate ratio of 0.80 as an initial investigation trigger, not as a legal determination or proof of discrimination.

### 4. Concrete fairness improvements

**Fix 1 – Remove irrelevant ranking features**

The system should not use college prestige, personal background or employment gaps as automatic positive or negative ranking factors unless there is a clearly justified, job-related requirement.

It should prioritise actual qualifications, clinical skills and relevant experience.

**Fix 2 – Regular fairness audits**

Compare ranking outcomes across synthetic and appropriately governed audit groups.

Measure selection rates, exposure at top-k and ranking quality. Investigate disparities and identify whether they arise from data quality, extraction errors, feature design or scoring rules.

Protected characteristics should not be used as routine ranking inputs.

### 5. Preventing maternity, illness and caregiving penalties

Employment gaps should not automatically reduce a candidate's score.

The system should:

- Exclude employment-gap duration as a negative ranking feature.
- Avoid treating maternity leave or caregiving as evidence of lower professional ability.
- Calculate relevant clinical experience from actual work experience rather than simply using the number of calendar years since graduation.
- Allow candidates to correct extracted employment information.
- Evaluate skills and qualifications independently of personal circumstances.

The ranking model should not require candidates to disclose gender to receive fair treatment.

For fairness auditing, appropriately governed synthetic test data can be used. Any real protected-characteristic audit data would require legal, privacy and governance review.

## D3. Responding to Incident 2 Under the DPDP Act, 2023

### Incident summary

A doctor with 11 years of ICU experience was ranked 212th because the system referred to an employment gap caused by maternity leave.

The doctor subsequently requested access to her personal information and erasure of her data.

Hirrx should treat this as a privacy and fairness issue and investigate the ranking system's use of employment-gap information.

### 1. Notice and transparency

Hirrx should provide a clear privacy notice explaining:

- What personal information is collected.
- Why the information is collected.
- How resume matching and ranking work.
- How long information is retained.
- With whom information may be shared.
- How candidates can exercise applicable data rights.
- How candidates can contact the grievance or privacy team.

### 2. Consent and lawful processing

Hirrx should identify the applicable lawful basis for processing personal data under the DPDP Act.

Where consent is the basis, it should be free, specific, informed, unconditional and unambiguous, with a clear affirmative action.

The system should record consent and provide a mechanism for withdrawal where consent is relied upon.

The organisation should not assume that uploading a resume automatically permits every possible use of that data.

### 3. Access and correction

The platform should provide a process for candidates to request access to their personal information and correction of inaccurate information, subject to applicable law.

For example, the doctor should be able to identify and correct inaccurate employment-gap information.

### 4. Erasure

When a valid erasure request is received, Hirrx should assess its legal obligations and any applicable retention requirements.

If erasure is required, the organisation should delete or appropriately dispose of the relevant personal data from active systems and other locations as required by law.

### 5. Grievance handling

Hirrx should provide an accessible grievance mechanism.

A grievance should be recorded, acknowledged, investigated and resolved within the applicable statutory or policy timelines.

### 6. Handling embeddings, caches, logs and backups

Deleting only the original resume file is insufficient if personal information remains in other systems.

The deletion workflow should cover:

| Data location | Required action |
|---|---|
| Original resume | Delete or securely dispose of the file when required |
| Structured candidate database | Delete or anonymise applicable personal information |
| Vector database | Remove embeddings linked to the candidate |
| Search index | Remove candidate records and indexed references |
| Application cache | Invalidate cached candidate information |
| Ranking results | Remove or update affected candidate records |
| Logs | Remove personal information where required and legally permissible |
| Backups | Apply the approved backup deletion or expiry process |
| Exported reports | Identify and manage copies under the applicable retention policy |

### 7. Vector database erasure process

I would implement a candidate-specific deletion workflow.

1. Assign every candidate a unique internal identifier.
2. Store the identifier as metadata with every embedding.
3. Maintain a mapping between candidate records and their indexed vectors.
4. Receive and verify the erasure request.
5. Delete the candidate's embeddings using the candidate identifier.
6. Remove the associated search-index records.
7. Invalidate caches and update ranking results.
8. Identify downstream copies and backups.
9. Record the deletion operation in an audit log without unnecessarily retaining the deleted personal information.
10. Verify that a new search cannot retrieve the deleted candidate's data.

### 8. Legal points requiring verification

The DPDP Act, 2023 and its implementation rules should be reviewed with legal counsel before launch.

I would specifically verify:

- Applicable commencement and enforcement provisions.
- Current notified rules and implementation timelines.
- The organisation's role and obligations as a Data Fiduciary.
- Applicable notice and consent requirements.
- The scope and exceptions relating to access, correction and erasure.
- Data retention and legal preservation requirements.
- Grievance procedures and applicable timelines.
- Any applicable cross-border processing restrictions.
- Security safeguards and breach-response obligations.

I would not assume that every deletion request requires immediate removal from every backup regardless of applicable legal retention requirements. The exact approach must be confirmed with counsel.

### Final recommendation

Hirrx should implement privacy-by-design, candidate-specific deletion, transparent ranking and regular fairness audits.

The system must evaluate professional suitability based on relevant qualifications, clinical skills and experience. Maternity leave, illness and caregiving should not be treated as negative indicators of professional ability.

---

# Part E – Coding Assignment: Implementation and Evidence

## E1. Grounded Question Answering – NEET.info

I implemented a Python-based grounded question-answering prototype using synthetic documents.

### Dataset

The prototype contains 25 synthetic documents covering:

- Six medical colleges.
- Fee information for the 2025-26 and 2026-27 sessions.
- Four bond-related records.
- Admission-related information.
- Additional general-information documents used as retrieval noise.

Each document contains metadata such as college, session year, document type and source ID.

### Retrieval architecture

The retrieval pipeline uses:

1. BM25 keyword retrieval.
2. Dense embedding retrieval using a sentence-transformer model.
3. Reciprocal Rank Fusion to combine retrieval results.
4. Metadata filtering by session, college and document type.
5. Grounded answer generation with document citations.
6. Numeric validation before returning an answer.

The system refuses questions when the requested information is not available in the indexed documents.

The answer generator is a deterministic, rule-based prototype rather than a fully integrated production LLM.

### Numeric guard

A numeric guard validates generated answers against the retrieved source content.

If the answer contains unsupported numbers, it should be blocked or rewritten.

For production, this validation should be strengthened to verify that each numeric value is supported by the correct cited document, college, session and fee category.

## E2. Evaluation Script

I created an evaluation dataset containing 40 questions to measure the accuracy and reliability of the NEET.info assistant.

### Evaluation dataset

- Total questions: 40.
- Answerable questions: 32.
- Unanswerable questions: 8.
- Includes English questions.
- Includes 10 Romanised Hindi questions.
- Includes 10 Romanised Bengali questions.
- Includes questions that require the system to refuse unsupported information.

### Evaluation metrics

The evaluation measures:

- Recall@5.
- Mean Reciprocal Rank (MRR).
- Citation Precision.
- Numeric Faithfulness.
- Refusal Accuracy.

### Latest evaluation results

| Metric | Result |
|---|---:|
| Total questions | 40 |
| Answerable questions | 32 |
| Unanswerable questions | 8 |
| Recall@5 | 1.0000 |
| MRR | 0.9766 |
| Citation Precision | 100% |
| Numeric Faithfulness | 100% |
| Refusal Accuracy | 100% |

All 8 unanswerable questions were correctly refused.

### Failure analysis and improvements

The earlier evaluation identified failures in unsupported hostel-fee questions. The system initially returned tuition-fee information because the word "fee" caused an incorrect category match.

I corrected the answer-generation logic to identify unsupported categories before general fee questions.

Another issue occurred with an admission-document question. The system retrieved the correct document but did not recognise admission as a supported information type. I updated the answer generator to support admission-document questions and attach the appropriate citation.

After these improvements, the latest evaluation achieved 100% citation precision.

The numeric-faithfulness metric checks expected numeric values against the evaluation data. It should not be interpreted as proof that every numeric statement has been independently validated against the exact cited source in a production environment.

The latest NEET.info evaluation run reports citation precision of 100% (1.0000). This is the prototype evaluation result; the separate production release gate still requires independent verification on the reviewed golden set. The prototype has not yet reported nDCG@10 or p95 latency measurements, so those release-gate criteria remain unverified.

## E3. Resume-Job Matcher – Hirrx Match

I implemented a synthetic resume-matching prototype.

### Dataset

- 30 synthetic doctor candidate records.
- 5 synthetic job descriptions.
- Skills, qualifications and experience fields.
- Two synthetic groups for fairness analysis.

### Matching architecture

The matcher uses:

- Structured resume information.
- Skill matching.
- Semantic similarity.
- Experience scoring.
- Mandatory qualification checks.
- Final ranking and candidate explanations.

The proposed scoring formula is:

**Final score = 80% skill and qualification match + 20% relevant experience score.**

Candidates who do not meet mandatory qualifications are flagged for review rather than being presented as fully eligible.

### Latest Hirrx evaluation results

The latest evaluation completed successfully with:

- 30 synthetic doctor candidates.
- 5 synthetic job descriptions.
- 150 candidate-job comparisons.

| Job | Job ID | Top Candidate | Match Percentage |
|---|---|---|---:|
| General Physician | EVAL_JOB_001 | Dr. Rahul Sharma | 100% |
| Cardiologist | EVAL_JOB_002 | Dr. Priya Reddy | 100% |
| Pediatrician | EVAL_JOB_003 | Dr. Ananya Rao | 100% |
| Emergency Medicine Physician | EVAL_JOB_004 | Dr. Rahul Sharma | 84% |
| General Medicine Specialist | EVAL_JOB_005 | Dr. Rahul Sharma | 68% |

These are prototype matching scores generated from the synthetic evaluation dataset. They are not independently verified measures of clinical suitability.

### Fairness Report – Evaluation Findings and Actions

The fairness evaluation was conducted using 30 synthetic doctor candidates across five job roles. The dataset contains two synthetic groups, Group A and Group B, with 15 candidates in each group. Group labels are excluded from candidate scoring.

The evaluation compares the selection rates of both groups among the top 10 candidates for each job.

**Per-job fairness results**

| Job | Group A selected | Group B selected | Selection-rate ratio | Status |
|---|---:|---:|---:|---|
| General Physician | 5 | 5 | 1.0000 | No threshold alert |
| Cardiologist | 5 | 5 | 1.0000 | No threshold alert |
| Pediatrician | 5 | 5 | 1.0000 | No threshold alert |
| Emergency Medicine Physician | 4 | 6 | 0.6667 | Investigation required |
| General Medicine Specialist | 6 | 4 | 0.6667 | Investigation required |

The overall selection-rate ratio across the five jobs was 1.0000. Each group received 25 top-10 selections across the five jobs.

**Interpretation**

Three jobs showed equal selection rates for both groups, with a ratio of 1.0.

Two jobs showed a selection-rate ratio of 0.6667, below the exploratory investigation threshold of 0.80:

- Emergency Medicine Physician.
- General Medicine Specialist.

These differences require further investigation. An equal overall ratio does not eliminate job-specific differences.

**Proposed actions**

1. Review the skills, qualifications and experience requirements for the two flagged jobs.
2. Check whether candidate profiles or job criteria create unintended selection differences.
3. Review ranking explanations and selection outcomes for both groups.
4. Conduct further testing with a larger and more representative dataset.
5. Re-run the fairness evaluation after any approved changes.

**Limitations**

- The groups are synthetic and do not represent actual gender or demographic identities.
- The dataset contains only 30 candidates.
- Group labels are excluded from candidate scoring.
- A ratio below 0.80 is an exploratory investigation flag, not proof of discrimination or a legal compliance determination.
- Human review and further testing are necessary before production deployment.

These results demonstrate the fairness-monitoring process; they do not prove that the system is completely free from bias.


### Employment-gap fairness test

I added tests to compare candidates with identical qualifications, skills and experience, with and without an employment-gap field.

The tests verify that maternity leave and caregiving gaps do not reduce the candidate's matching score.

## E4. Engineering Quality

The project includes:

- Python modules for retrieval and answer generation.
- Numeric guard validation.
- Resume parsing.
- Resume matching.
- Evaluation datasets.
- Fairness reporting.
- Unit tests.
- README documentation.
- Requirements file.
- A top-level execution runner.

The project uses open-source Python libraries and synthetic data. It does not require a paid AI API.

The answer-generation component is implemented using deterministic rules rather than a fully integrated production LLM. OCR support for scanned resumes and production-scale performance still require additional work.

### Current testing evidence

The complete automated test suite successfully completed:

**21 tests passed.**

The project also completed both evaluation runners successfully.

### Running the project

Run the following command from the project root after activating the virtual environment:

```powershell
python main.py
```

This automatically executes:

1. NEET.info evaluation.
2. Hirrx evaluation and fairness analysis.
3. Automated tests.

### Latest combined execution result

```text
PASSED: NEET Evaluation

PASSED: Hirrx Evaluation

PASSED: Automated Tests

21 passed

================================
 ALL EVALUATIONS AND TESTS PASSED
================================
```

The NEET.info evaluation can also be run separately:

```powershell
python -m neet_assistant.evaluation.run_neet_evaluation
```

The Hirrx evaluation can be run separately:

```powershell
python -m hirrx_match.evaluation.run_evaluation
```

The automated tests can be run separately:

```powershell
python -m pytest -q
```

### Two-week improvement plan

1. Integrate a local open-weight language model of up to 8B parameters, if hardware resources permit.
2. Improve OCR and scanned-document processing.
3. Expand the Romanised Hindi and Bengali evaluation dataset.
4. Strengthen numeric validation and citation-to-claim checking.
5. Benchmark retrieval and matching performance on larger datasets.
6. Improve fairness evaluation and candidate explanations.
7. Add secure authentication, access control and audit logging.

---

# Part F – Build or Buy: Three-Year Cost Analysis

## F1. Three-Year Total Cost of Ownership

The comparison considers:

1. Existing on-premises workstation without a second GPU.
2. On-premises workstation with a second GPU.
3. A hypothetical cloud-hosted API plan using the supplied token prices.

The founder has rejected hosted APIs for personal data. Therefore, the cloud option is only a financial comparison under the hypothetical assumption that only permitted anonymised, non-personal text is sent externally.

### 1. Workload assumptions

For an illustrative annual estimate, I assume:

- 120 counselling-season days at 22,000 chats/day.
- One result day at 60,000 chats.
- 244 remaining days at 1,500 chats/day.
- Six turns per chat.
- 3,200 input tokens per request.
- 280 output tokens per request.

Annual chat volume:

120 × 22,000 = 2,640,000 chats.

1 × 60,000 = 60,000 chats.

244 × 1,500 = 366,000 chats.

Total:

**3,066,000 chats/year.**

Three-year volume:

3,066,000 × 3 = **9,198,000 chats**.

### 2. Three-year token volumes

Input tokens per chat:

6 × 3,200 = 19,200 tokens.

Output tokens per chat:

6 × 280 = 1,680 tokens.

Annual input tokens:

3,066,000 × 19,200 = 58,867,200,000 tokens.

Annual output tokens:

3,066,000 × 1,680 = 5,150,880,000 tokens.

Three-year input tokens:

176,601,600,000 tokens.

Three-year output tokens:

15,452,640,000 tokens.

### 3. Hypothetical cloud cost

Supplied cloud API prices:

- Input: INR 42 per million tokens.
- Output: INR 170 per million tokens.

Three-year input cost:

176,601.6 million tokens × INR 42 = INR 7,417,267.20.

Three-year output cost:

15,452.64 million tokens × INR 170 = INR 2,626,948.80.

Total three-year cloud API cost:

**INR 10,044,216.00.**

This excludes additional cloud infrastructure, storage, networking and support costs.

### 4. On-premises power calculation

Given:

- Average load: 1.2 kW.
- Idle power: 0.35 kW.
- Electricity price: INR 9.80/kWh.

Assumption: The workstation runs at 1.2 kW for 8 hours/day and at 0.35 kW for the remaining 16 hours/day.

Daily energy consumption:

(1.2 × 8) + (0.35 × 16)

= 9.6 + 5.6

= 15.2 kWh/day.

Annual energy consumption:

15.2 × 365 = 5,548 kWh.

Annual electricity cost:

5,548 × 9.80 = INR 54,370.40.

Three-year electricity cost:

54,370.40 × 3 = **INR 163,111.20.**

This is an illustrative operating assumption. Actual consumption should be measured using a power meter.

### 5. Other three-year costs

| Cost item | Three-year estimate |
|---|---:|
| Existing workstation purchase | INR 14,80,000 (already purchased; sunk cost) |
| UPS and cooling setup | INR 2,10,000 |
| UPS and cooling upkeep | INR 2,34,000 |
| Electricity | INR 1,63,111 |
| Junior engineer | INR 19,80,000 |
| Own engineering time | 36 × monthly CTC |
| Replacement and hardware risk reserve | INR 1,48,000 |

The replacement-risk reserve of INR 1,48,000 is an illustrative planning reserve equal to 10% of the original workstation cost. It is not a quoted replacement cost.

The monthly CTC is represented as a variable because the final cost should use the actual agreed compensation.

### 6. On-premises cost without second GPU

Three-year incremental cost, excluding the already purchased workstation:

UPS setup + upkeep + electricity + junior engineer + replacement reserve + own engineering cost.

= 2,10,000 + 2,34,000 + 1,63,111 + 19,80,000 + 1,48,000 + 36 × monthly CTC.

= **INR 27,35,111 + 36 × monthly CTC.**

### 7. On-premises cost with second GPU

Second GPU purchase:

INR 8,90,000.

Assume a 10% replacement-risk reserve on the second GPU:

INR 89,000.

Three-year incremental cost:

27,35,111 + 8,90,000 + 89,000.

= **INR 37,14,111 + 36 × monthly CTC.**

This assumes the existing UPS and cooling infrastructure can support the additional GPU. Any necessary power, cooling or chassis upgrades must be quoted separately.

### 8. Three-year cost comparison

| Option | Three-year estimated cost |
|---|---:|
| On-premises without second GPU | INR 27.35 lakh + 36 × monthly CTC |
| On-premises with second GPU | INR 37.14 lakh + 36 × monthly CTC |
| Hypothetical cloud API only | INR 100.44 lakh |

For a fair comparison, staffing costs should be considered separately because engineering and operational staff may also be needed in the cloud scenario.

The existing workstation purchase of INR 14.8 lakh is a sunk cost. It should be shown for transparency but excluded from the incremental purchase decision.

### 9. Cost per 1,000 chats

Three-year chats: 9,198,000.

Number of 1,000-chat units:

9,198,000 ÷ 1,000 = 9,198.

On-premises without second GPU, excluding the CTC variable:

INR 27,35,111 ÷ 9,198 = approximately **INR 297 per 1,000 chats**.

On-premises with second GPU, excluding the CTC variable:

INR 37,14,111 ÷ 9,198 = approximately **INR 404 per 1,000 chats**.

Cloud API cost:

INR 10,044,216 ÷ 9,198 = approximately **INR 1,092 per 1,000 chats**.

These are blended illustrative costs based on the assumptions above, not a production invoice. The own engineering CTC and any additional infrastructure costs should be added when calculating the final fully loaded cost.

### 10. Cost per resume ranked

For illustration, assume the initial backlog of 240,000 resumes is processed once and 4,000 new resumes arrive each week for three years.

New resumes over three years:

4,000 × 52 × 3 = 624,000.

Total resumes processed:

240,000 + 624,000 = **864,000 resumes**.

The three-year on-premises cost without the second GPU, excluding the CTC variable:

INR 27,35,111 ÷ 864,000 = approximately **INR 3.17 per resume**.

This is a blended shared-platform cost divided by the number of resumes. It is not the incremental cost of ranking one resume, because the same workstation also serves NEET.info.

A more accurate product-specific cost requires measuring the GPU-hours and electricity consumed by Hirrx separately.

### 11. Break-even analysis

Based on the illustrative three-year figures:

- On-premises without second GPU: approximately INR 27.35 lakh.
- Hypothetical cloud API: approximately INR 100.44 lakh.

The cloud API cost is substantially higher under the assumed traffic and token prices.

However, this comparison does not prove that the GPU can serve the projected workload. Throughput, latency, reliability, maintenance and staffing must also be considered.

**Recommendation:** Use the existing on-premises infrastructure first. Do not purchase a second GPU until load tests establish that it is required.

## F2. Renting Spare GPU Hours at Night

The founder has asked whether WeAI Labs can rent unused GPU capacity to outside clients.

### 1. Estimated spare hours

The overnight window is eight hours.

The estimated Hirrx GPU processing requirement is 6.35 hours under the stated planning assumptions.

The theoretical remaining time is:

8 − 6.35 = **1.65 hours per night**.

However, this is not guaranteed spare capacity. OCR completion, failed batches, retries, new resumes and operational delays may reduce it.

I would only consider external workloads when the internal queue is empty and the next counselling peak is not at risk.

### 2. Illustrative rental price

For initial financial planning, I would test an indicative price of INR 500 per GPU-hour.

If 1.65 hours were available every night:

1.65 × 365 = 602.25 hours/year.

602.25 × INR 500 = approximately INR 3,01,125 per year in theoretical gross revenue.

This is an illustrative pricing and utilisation scenario, not a confirmed market rate or guaranteed revenue. Actual pricing should be validated against operating costs, support requirements and demand.

### 3. Security and isolation conditions

I would insist on:

- Separate virtual machines or strongly isolated containers.
- Separate storage and encryption keys.
- No access to internal student or doctor databases.
- No shared application credentials.
- Strict network and firewall rules.
- Deletion of external client data after the agreed retention period.
- Monitoring and audit logs.
- No external workloads during internal peak demand.
- Contractual confidentiality and data-processing terms.
- Security approval before onboarding any external client.

**Recommendation:** Internal workloads should always receive priority. Renting spare GPU hours should be considered only after security isolation and reliable spare capacity are demonstrated.

## F3. Fourteen-Week Implementation Plan

The project begins on 1 December 2026 and targets launch by 15 March 2027.

| Period | Milestone | Expected outcome |
|---|---|---|
| Week 1: Dec 1–7 | Requirements and architecture | Finalise architecture, data flow, privacy and hardware plan |
| Week 2: Dec 8–14 | Document ingestion | Build official document collection, OCR and metadata pipeline |
| Week 3: Dec 15–21 | Retrieval implementation | Implement hybrid retrieval and session filtering |
| Week 4: Dec 22–28 | Grounded answer generation | Implement citations, refusal and numeric guard |
| Week 5: Dec 29–Jan 4 | Evaluation development | Expand golden set and measure retrieval quality |
| Week 6: Jan 5–11 | Regional-language support | Improve Hindi and Bengali Romanised query handling |
| Week 7: Jan 12–18 | Hirrx extraction | Improve resume parsing and structured candidate data |
| Week 8: Jan 19–25 | Resume matching | Implement embeddings, eligibility rules and re-ranking |
| Week 9: Jan 26–Feb 1 | Fairness and privacy | Run fairness audits and implement deletion workflows |
| Week 10: Feb 2–8 | Performance testing | Benchmark GPU throughput, concurrency and latency |
| Week 11: Feb 9–15 | Security and monitoring | Implement access control, logging and operational alerts |
| Week 12: Feb 16–22 | Integration testing | Test both applications together on one GPU |
| Week 13: Feb 23–Mar 1 | Pilot and corrections | Run user acceptance tests and fix critical issues |
| Week 14: Mar 2–15 | Production readiness | Final release review, documentation and controlled launch |

### Three biggest risks

**Risk 1 – Incorrect counselling information**

Old or incorrectly indexed documents may cause wrong fee or bond answers.

Mitigation: Versioned documents, strict metadata filtering, numeric validation and official citations.

**Risk 2 – GPU capacity and latency**

The single GPU may not meet peak result-day throughput and response-time targets.

Mitigation: Continuous batching, prefix caching, workload scheduling, load testing and a documented second-GPU decision.

**Risk 3 – Resume bias and personal-data exposure**

Incorrect ranking features or incomplete deletion workflows could harm candidates and create legal risk.

Mitigation: Fairness audits, exclusion of irrelevant employment-gap features, access controls, privacy processes and deletion verification.

### Go / No-Go launch criteria

The product should launch only when:

- NEET.info meets the approved retrieval and citation thresholds.
- Numeric faithfulness is 100% on the release test set.
- Unanswerable questions are correctly refused.
- p95 latency targets are met under representative load testing.
- Hirrx ranking quality and fairness have been reviewed.
- Candidate correction and erasure workflows have been tested.
- Security and access-control checks are complete.
- Critical defects have been resolved.
- Operational monitoring and rollback procedures are ready.

If any critical accuracy, privacy or performance requirement fails, the affected product should not be released until the issue is resolved.

---

# Part G – Written Recommendation to the Founder

## G1. Executive Summary

### Private LLM Platform for NEET.info and Hirrx

**Recommendation**

I recommend building a private AI platform using the existing NVIDIA RTX 6000 48 GB workstation rather than immediately purchasing additional hardware or depending on external hosted AI APIs for personal data.

The platform will support two applications: NEET.info Counsellor Assist and Hirrx Match.

For NEET.info, I recommend Model L with 4-bit weight quantisation, hybrid retrieval and strict source-grounded answer generation. The system will use official counselling notices, fee gazettes, seat matrices and college prospectuses. Every important factual number will be checked against the correct source and session. When information is unavailable or conflicting, the assistant will refuse rather than guess.

For Hirrx, I recommend structured resume extraction, multilingual embeddings, rule-based eligibility checks and cross-encoder re-ranking. Candidate explanations will be generated from actual qualifications, skills and experience. Maternity, illness and caregiving gaps will not be used as negative ranking features.

The coding prototype demonstrates hybrid retrieval, session filtering, numeric validation, synthetic resume matching and fairness reporting. The latest NEET.info evaluation achieved Recall@5 of 1.00, MRR of 0.9766, citation precision of 100%, numeric faithfulness of 100% and refusal accuracy of 100% across 40 questions, including 8 unanswerable questions.

The Hirrx prototype evaluated 30 synthetic candidates against 5 synthetic jobs, producing 150 comparisons. The top match was Dr. Rahul Sharma (100.0%) for General Physician, Dr. Priya Reddy (100.0%) for Cardiologist, Dr. Ananya Rao (100.0%) for Pediatrician, Dr. Rahul Sharma (84.0%) for Emergency Medicine Physician, and Dr. Rahul Sharma (68.0%) for General Medicine Specialist. Its fairness evaluation found no threshold alert for the first three jobs and identified two job-level selection-rate differences requiring investigation. The combined automated test suite completed with 21 tests passing.

Further work is required for production LLM integration, OCR scalability, performance benchmarking, security hardening and the full 500-question golden set.

The initial three-year incremental on-premises estimate is approximately INR 27.35 lakh plus the actual cost of my engineering time, excluding the already purchased workstation. A second GPU would increase the estimate to approximately INR 37.14 lakh plus engineering time.

The hypothetical cloud API comparison is approximately INR 100.44 lakh over three years using the supplied token prices and stated workload assumptions. Cloud hosting for personal data is not recommended under the founder's current requirement.

I recommend a 14-week implementation plan from 1 December 2026 to 15 March 2027, with controlled pilots and measurable go/no-go criteria.

**Decisions requested this week:**

1. Approve the proposed single-GPU architecture for the initial implementation.
2. Approve the document-quality, privacy and fairness requirements.
3. Allow performance benchmarking before any second-GPU purchase.
4. Approve the staged 14-week development and testing plan.

The objective is not simply to build an AI chatbot or resume-ranking tool. It is to build a private, explainable and reliable AI platform that protects user data and supports business decisions with verifiable evidence.

## G2. The One Thing I Would Challenge in the Existing Plan

The biggest issue I would challenge is the assumption that a model can fill gaps in missing information and still provide a reliable answer.

For NEET.info, an incorrect fee or bond amount can directly affect a family's financial and counselling decisions. A confident answer is not necessarily a correct answer.

I would explain to the founder that retrieval quality, document versioning and numeric validation are just as important as model quality.

The assistant must never invent an answer simply to avoid saying "I don't know." It should retrieve evidence, verify the source and refuse when the information cannot be established.

For Hirrx, I would apply the same principle: a matching score should be supported by actual qualifications, skills and relevant experience. The system should not use maternity leave, illness or caregiving as negative indicators.

**My recommendation is to prioritise trust, privacy, fairness and measurable performance over launching quickly with an unreliable AI system.**