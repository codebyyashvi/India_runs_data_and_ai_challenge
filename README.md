# Intelligent Candidate Discovery & Ranking System

This repository contains the end-to-end solution for ranking candidates from a pool of 100,000 resumes (`candidates.jsonl`) for the **Senior AI Engineer (Founding Team)** role at Redrob.

The system is designed to run locally, offline, and satisfy strict CPU and memory constraints while generating highly accurate rankings and non-templated, fact-based justifications.

---

## 🚀 Execution & Setup

### Prerequisites
Install the required packages (only standard, lightweight libraries are used to keep execution fast and memory usage minimal):
```bash
pip install -r requirements.txt
```

### Running the Ranker
The ranking script processes the candidate pool (accepts either `.jsonl` or `.jsonl.gz`) and generates a formatted submission file `submission.csv` containing the top 100 candidate IDs, their ranks, composite scores, and generated reasoning strings:
```bash
python rank.py --candidates candidates.jsonl --out submission.csv
```

---

## 🏗️ System Architecture

To process **100,000 candidates** in **under 5 minutes** on a single CPU, the system uses an optimized, deterministic multi-factor pipeline:

```mermaid
graph TD
    A[100,000 Candidates in candidates.jsonl] --> B[Step 1: Text Concatenation & Tokenization]
    B --> C[Step 2: Custom TF-IDF Fitting & Transformation]
    C --> D[Step 3: Cosine Similarity vs. Job Description]
    C --> E[Step 4: Heuristic Rule-Based Scoring]
    C --> F[Step 5: Behavioral Engagement Evaluation]
    C --> G[Step 6: Experience & Company Quality Checks]
    D & E & F & G --> H[Step 7: Composite Score Calculation]
    H --> I[Step 8: Location & Relocation Adjustments]
    I --> J[Step 9: Honeypot & Anomaly Filtering]
    J --> K[Step 10: Sorting, Ranking & Fact-Based Reasoning]
    K --> L[Output: Top 100 candidates in submission.csv]
```

---

## 🛠️ Key Technical Components

### 1. Custom Text Normalization & Tokenization
To capture multi-word industry terminology without the overhead of heavy NLP models, `rank.py` performs custom cleaning:
*   **Phrase Normalization**: Important multi-word concepts are collapsed into single tokens (e.g., `"vector databases"` $\rightarrow$ `vector_databases`, `"A/B testing"` $\rightarrow$ `ab_testing`, `"production machine learning"` $\rightarrow$ `production_ml`).
*   **Stopword Filtering**: Standard English stopwords are removed to eliminate grammatical noise.
*   **Text Representation**: A consolidated text document is created for each candidate by joining their `headline`, `summary`, and `career_history` (job titles and descriptions).

### 2. Custom TF-IDF Vectorizer
Instead of loading heavy, external deep learning packages, `rank.py` uses a custom-built, highly-optimized `SimpleTfidfVectorizer`:
*   **DF Filtering**: Ignores terms appearing in $< 2$ documents (to drop rare typos) or in $> 98\%$ of documents (to drop overly common words), reducing the vocabulary size and memory footprint.
*   **Sublinear TF Scaling**: Replaces raw term frequencies with $1 + \log(\text{count})$ to prevent long profiles with repetitive keywords from dominating.
*   **Sparse Cosine Similarity**: Compares each candidate's sparse TF-IDF vector against a condensed, keyword-rich representation of the Job Description.

### 3. Adversarial Trap & Honeypot Detection
The dataset contains **42 known honeypot candidates** and adversarial trap profiles. The system implements programmatic checks (`detect_honeypot`) to automatically apply a zero-score penalty (disqualification) to profiles that match:
1.  **Job Duration Mismatch**: Any job duration in career history exceeds the candidate's total years of experience (with a $0.5$ year tolerance).
2.  **Expert Skills with Zero Duration**: Candidate claims `"expert"` proficiency in skills but has `duration_months == 0` for all of them.
3.  **Skill Contradiction**: Candidate claims `"expert"` or `"advanced"` proficiency, but has $\le 2$ months of experience.
4.  **Excessive Expertise**: Candidate lists $\ge 10$ expert skills but has $\le 3$ total years of experience.
5.  **Salary Anomalies**: Minimum expected salary is higher than the maximum expected salary.
6.  **Unrealistic Career Progression**: Candidate lists $\ge 3$ senior/leadership roles (e.g., Manager, Director, Lead) in their history despite having $\le 2.0$ total years of experience.

### 4. Multi-Factor Scoring Formula
The final score is a weighted composite of text similarity, technical rules, behavioral signals, experience levels, and company quality:

$$\text{Final Score} = \left( 0.30 \times S_{\text{tfidf}} + 0.25 \times S_{\text{rule}} + 0.25 \times S_{\text{behavior}} + 0.10 \times S_{\text{exp}} + 0.10 \times S_{\text{company}} \right) \times P_{\text{location}} \times P_{\text{honeypot}}$$

#### A. TF-IDF Similarity ($30\%$ Weight)
*   Calculates the cosine similarity between the candidate's custom TF-IDF vector and the Job Description vector.

#### B. Rule-Based Match ($25\%$ Weight)
*   Evaluates the presence of five core technical competency areas required by the JD: **Retrieval Systems**, **Recommendation Engines**, **Vector Databases**, **Evaluation Frameworks (NDCG/MRR/MAP)**, and **Production ML Pipelines (MLOps/Deployment)**.

#### C. Behavioral Scorer ($25\%$ Weight)
*   Leverages the `redrob_signals` object to compute candidate responsiveness and reliability:
    *   **Availability**: `open_to_work_flag` (1.0 if True, 0.5 if False) (weight: $20\%$)
    *   **Recruiter Response Rate**: `recruiter_response_rate` (weight: $20\%$)
    *   **Response Speed**: Sigmoid penalty on `avg_response_time_hours` (weight: $10\%$)
    *   **Interview Reliability**: `interview_completion_rate` (weight: $15\%$)
    *   **Activity Date Recency**: Exponential decay on `last_active_date` relative to the baseline date `2026-06-15` (weight: $15\%$)
    *   **Job Seeking Activity**: Normalized count of `applications_submitted_30d` (weight: $10\%$)
    *   **Notice Period**: 1.0 for $\le 30$ days, decreasing down to 0.2 for $> 90$ days (weight: $10\%$)

#### D. Years of Experience ($10\%$ Weight)
*   Scores candidates based on their total years of experience against the ideal target of **5-9 years**:
    *   5–9 years: $1.0$
    *   4–10 years: $0.8$
    *   3–12 years: $0.5$
    *   2–15 years: $0.3$
    *   Outside: $0.1$

#### E. Company Quality ($10\%$ Weight)
*   Classifies previous employers based on company names and industry tags to distinguish product companies from service/consulting providers:
    *   **Product-Only History**: $1.0$ score
    *   **Mixed Product/Service**: $0.7$ score
    *   **Service/Consulting-Only** (e.g., TCS, Infosys, Wipro, Accenture, Cognizant): Penalized with a $0.1$ score (highly penalized per the JD requirement).

#### F. Location & Relocation Multiplier
*   The job requires candidates to be based in India. If the candidate is located abroad and:
    *   Is willing to relocate: $0.8$ multiplier.
    *   Is not willing to relocate: $0.3$ multiplier.

---

## 📝 Automated Fact-Based Reasoning

To excel in manual review, the script dynamically compiles a **2-sentence justification** for each candidate in the top 100:
*   **First Sentence**: Focuses on core credentials—highlighting years of experience, current title, matched technical sub-systems (e.g. vector databases, MLOps, retrieval systems), and employer profile types (product vs. service).
*   **Second Sentence**: Summarizes behavioral strengths (responsiveness, open-to-work status, GitHub activity) and logistical concerns (e.g., long notice periods or relocation constraints).
*   **Rank Consistency**: Ensures the tone matches the candidate's rank (e.g., highly positive for Rank 1, realistic/adjacent skill match for Rank 100).
*   **No Hallucinations**: Only references fields and values explicitly found in the candidate's JSON profile, ensuring factual correctness.

---

## 📂 Project Structure

```text
├── candidates.jsonl.gz             # Compressed candidate pool (100,000 records)
├── rank.py                         # Core execution script (load, score, rank, write)
├── requirements.txt                # System dependencies (tqdm, numpy)
├── PROJECT_APPROACH.md             # Detailed engineering design document
├── candidate_schema.json           # JSON Schema describing candidate profile objects
├── redrob_signals_doc_text.txt     # Reference document for behavioral signals
├── submission_spec_text.txt        # Guidelines and rules for submission
└── submission.csv                  # Generated ranking file (Top 100 candidates)
```
