# Intelligent Candidate Discovery & Ranking System

This repository contains the end-to-end solution for ranking candidates from a pool of 100,000 resumes (`candidates.jsonl`) for the **Senior AI Engineer (Founding Team)** role at Redrob.

The system is designed to run locally, offline, and satisfy strict CPU and memory constraints while generating highly accurate rankings and non-templated, fact-based justifications.

---

## 🚀 Execution & Setup

### Prerequisites
Install the required packages:
```bash
pip install -r requirements.txt
```

### Running the Ranker
The ranking script processes the candidate pool (accepts either `.jsonl` or `.jsonl.gz`) and generates a formatted submission file `submission.csv` containing the top 100 candidate IDs, their ranks, composite scores, and generated reasoning strings:
```bash
python rank.py --candidates candidates.jsonl --out submission.csv
```

### Validating the Submission
After generating `submission.csv`, run the self-audit script to verify format compliance, honeypot integrity, score monotonicity, and per-candidate component breakdowns — without needing any ground truth:
```bash
python audit.py --candidates candidates.jsonl --submission submission.csv
```

---

## 🏗️ System Architecture

To process **100,000 candidates** in **under 5 minutes** on a single CPU, the system uses an optimized, deterministic multi-factor pipeline:

```mermaid
graph TD
    A[100,000 Candidates in candidates.jsonl] --> B[Step 1: Text Concatenation & Phrase Normalization]
    B --> C[Step 2: sklearn TF-IDF Vectorization]
    C --> D[Step 3: TruncatedSVD / LSA — 150 components]
    D --> E[Step 4: LSA Cosine Similarity vs. Job Description]
    B --> F[Step 5: Heuristic Rule-Based Scoring]
    B --> G[Step 6: Behavioral Engagement Evaluation]
    B --> H[Step 7: Experience & Company Quality Checks]
    E & F & G & H --> I[Step 8: Composite Score Calculation]
    I --> J[Step 9: Honeypot & Anomaly Filtering]
    J --> K[Step 10: Location & Relocation Adjustment]
    K --> L[Step 11: Sorting, Ranking & Fact-Based Reasoning]
    L --> M[Output: Top 100 candidates in submission.csv]
```

---

## 🛠️ Key Technical Components

### 1. Custom Text Normalization & Tokenization
To capture multi-word industry terminology without the overhead of heavy NLP models, `rank.py` performs custom cleaning:
*   **Phrase Normalization**: Important multi-word concepts are collapsed into single tokens (e.g., `"vector databases"` → `vector_databases`, `"A/B testing"` → `ab_testing`, `"production machine learning"` → `production_ml`).
*   **Stopword Filtering**: Standard English stopwords are removed to eliminate grammatical noise.
*   **Text Representation**: A consolidated text document is created for each candidate by joining their `headline`, `summary`, and `career_history` (job titles and descriptions).

### 2. TF-IDF + Latent Semantic Analysis (LSA)
The similarity component uses a two-stage pipeline via scikit-learn:

*   **Stage 1 — TF-IDF**: `sklearn.TfidfVectorizer` with `sublinear_tf=True`, `min_df=2`, `max_df=0.98`. Sublinear TF scaling (1 + log(count)) prevents long profiles from dominating via keyword repetition. DF filtering drops rare typos and overly common terms.
*   **Stage 2 — TruncatedSVD (LSA)**: The TF-IDF matrix is projected into a 150-dimensional latent semantic space using `sklearn.TruncatedSVD`. This captures **synonym and related-term relationships** that raw TF-IDF misses — e.g., a candidate who writes "dense retrieval" and "bi-encoder" will score well against a JD that says "embedding-based search", even without exact token overlap.
*   **L2 Normalisation**: The LSA vectors are L2-normalised so that dot product equals cosine similarity.
*   **JD Projection**: The condensed job description string is passed through the same fitted vectorizer and SVD to produce `jd_lsa_vec`. Per-candidate similarity is `dot(lsa_matrix[i], jd_lsa_vec)`, clipped at 0 to handle rare SVD rotation artefacts.
*   **No external model downloads**: The SVD is fit live on the 100K candidate corpus — pure CPU, no internet, no pretrained weights.

### 3. Adversarial Trap & Honeypot Detection
The dataset contains known honeypot candidates and adversarial trap profiles. The system applies a zero-score penalty (disqualification) to profiles matching any of these checks:
1.  **Known IDs**: 42 hardcoded honeypot candidate IDs.
2.  **Job Duration Mismatch**: Any single job's duration exceeds the candidate's total years of experience (with a 0.5 year tolerance).
3.  **Expert Skills with Zero Duration**: Candidate claims `"expert"` proficiency in skills but has `duration_months == 0` for all of them.
4.  **Skill Contradiction**: Candidate claims `"expert"` or `"advanced"` proficiency, but has <= 2 months of experience in that skill.
5.  **Excessive Expertise**: Candidate lists >= 10 expert skills but has <= 3 total years of experience.
6.  **Salary Anomaly**: Minimum expected salary is higher than the maximum expected salary.
7.  **Unrealistic Career Progression**: Candidate lists >= 3 senior/leadership roles (Manager, Director, Lead, Principal, Architect) despite having <= 2.0 total years of experience.

### 4. Multi-Factor Scoring Formula
The final score is a weighted composite of semantic similarity, technical rules, behavioral signals, experience level, and company quality:

```
Final Score = (0.30 * S_lsa + 0.25 * S_rule + 0.25 * S_behavior + 0.10 * S_exp + 0.10 * S_company) * P_honeypot * P_location
```

#### A. LSA Cosine Similarity (30% Weight)
*   Dot product of the L2-normalised candidate LSA vector and the L2-normalised JD LSA vector. Captures latent semantic relevance beyond exact keyword match.

#### B. Rule-Based Match (25% Weight)
*   Evaluates the presence of five core technical competency areas required by the JD: **Retrieval Systems**, **Recommendation Engines**, **Vector Databases**, **Evaluation Frameworks (NDCG/MRR/MAP)**, and **Production ML Pipelines (MLOps/Deployment)**. Each matched category contributes 0.2 to the score.

#### C. Behavioral Scorer (25% Weight)
*   Leverages the `redrob_signals` object to compute candidate responsiveness and reliability:
    *   **Availability**: `open_to_work_flag` — 1.0 if True, 0.5 if False (weight: 20%)
    *   **Recruiter Response Rate**: `recruiter_response_rate` (weight: 20%)
    *   **Response Speed**: Inverse decay on `avg_response_time_hours` (weight: 10%)
    *   **Interview Reliability**: `interview_completion_rate` (weight: 15%)
    *   **Activity Recency**: Exponential decay on `last_active_date` relative to baseline `2026-06-15` (weight: 15%)
    *   **Job Seeking Activity**: Normalized count of `applications_submitted_30d` (weight: 10%)
    *   **Notice Period**: 1.0 for <= 30 days, decreasing to 0.2 for > 90 days (weight: 10%)

#### D. Years of Experience (10% Weight)
*   Scores candidates against the ideal target of **5-9 years**:
    *   5-9 years: 1.0
    *   4-10 years: 0.8
    *   3-12 years: 0.5
    *   2-15 years: 0.3
    *   Outside: 0.1

#### E. Company Quality (10% Weight)
*   Classifies previous employers based on company names and industry tags:
    *   **Product-Only History**: 1.0
    *   **Mixed Product/Service**: 0.7
    *   **Service/Consulting-Only** (e.g., TCS, Infosys, Wipro, Accenture, Cognizant): 0.1

#### F. Honeypot Penalty
*   Any candidate triggering a honeypot check receives a final score of 0.0 (full disqualification).

#### G. Location & Relocation Multiplier
*   India-based: 1.0x (no penalty).
*   Abroad, willing to relocate: 0.8x.
*   Abroad, not willing to relocate: 0.3x.

---

## 📝 Automated Fact-Based Reasoning

To excel in manual review, the script dynamically compiles a **2-sentence justification** for each candidate in the top 100:
*   **First Sentence**: Focuses on core credentials — years of experience, current title, matched technical sub-systems (e.g. vector databases, MLOps, retrieval systems), and employer profile type (product vs. service).
*   **Second Sentence**: Summarizes behavioral strengths (responsiveness, open-to-work status, GitHub activity) and logistical concerns (e.g., long notice periods or relocation constraints).
*   **Rank Consistency**: Tone matches the candidate's rank — highly positive for Rank 1, honest about gaps for Rank 100.
*   **No Hallucinations**: Only references fields and values explicitly found in the candidate's JSON profile.

---

## ✅ Self-Audit & Validation

`audit.py` provides a ground-truth-free validation suite that runs in ~15 seconds. It performs 9 checks:

| Check | What it verifies |
|---|---|
| Format: 100 rows | Exactly 100 data rows in submission |
| Format: ranks 1-100 | Each integer 1-100 appears exactly once |
| Format: no dup IDs | All 100 candidate_ids are unique |
| Format: monotone scores | Score at rank i >= score at rank i+1 |
| All IDs in candidates | Every submitted ID exists in `candidates.jsonl` |
| Zero honeypots top-100 | No detected honeypot in top 100 (spec disqualifies at >10%) |
| Score spread > 0.01 | Model is genuinely discriminating, not flat-ranking |
| All have reasoning | No empty reasoning strings |
| Unique reasoning | All 100 reasoning strings are substantively different |

It also prints a per-candidate breakdown table (implied LSA score, rule score, behavioral score, YoE, location multiplier) and distribution statistics (rule score histogram, YoE buckets, location split, behavioral signals for the top 10).

**Last audit result (2026-07-01): 9/9 passed.**
- Score range: 0.6661 - 0.8898 (spread: 0.2237)
- Zero honeypots in top 100
- 83/100 candidates in ideal 5-9 YoE band (avg: 6.7 years)
- 100% India-based in top 100
- All top-10 candidates: `open_to_work=True`, relevant ML/NLP/Search titles

---

## 📂 Project Structure

```text
├── candidates.jsonl             # Full candidate pool (100,000 records)
├── rank.py                      # Core execution script (load, score, rank, write)
├── audit.py                     # Self-validation script (format + integrity checks)
├── requirements.txt             # Dependencies: tqdm, numpy, scikit-learn, scipy
├── candidate_schema.json        # JSON Schema describing candidate profile objects
├── redrob_signals_doc_text.txt  # Reference document for behavioral signals
├── submission_spec_text.txt     # Submission rules and scoring spec
└── submission.csv               # Generated ranking file (Top 100 candidates)
```
