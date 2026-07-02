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

To process **100,000 candidates** in **under 5 minutes** on a single CPU, the system uses an optimized, deterministic multi-scorer pipeline:

```mermaid
graph TD
    A[100,000 Candidates in candidates.jsonl] --> B[Step 1: Get Validated Skills]
    B --> C[Step 2: Custom TF-IDF Fitting & Multi-segment Transformation]
    C --> D[Step 3: Score 8 Modular Components]
    
    D --> D1[Technical Scorer: Multi-text TF-IDF Cosine Similarity]
    D --> D2[JD Alignment: 8 conceptual dimensions & experience band]
    D --> D3[Behavioral Scorer: Linear engagement signals]
    D --> D4[Availability Scorer: Non-linear hiring probability]
    D --> D5[Company Quality Scorer: Product/Startup/Consulting classification]
    D --> D6[Growth Scorer: Chronological role progression & velocity]
    D --> D7[Location Scorer: Geographic relocation alignment]
    D --> D8[Trustworthiness Scorer: Timeline & Honeypot detection]
    
    D1 & D2 & D3 & D4 & D5 & D6 & D7 & D8 --> E[Composite Score Weighted Sum]
    E --> F[Apply Multipliers: Location & Trustworthiness]
    F --> G[Step 4: Sorting & Ranking]
    G --> H[Step 5: Fact-Based, Non-Templated Reasoning Generator]
    H --> I[Output: Top 100 candidates in submission.csv]
```

---

## 🛠️ Key Technical Components

### 1. Skill Validation & Concept Matching
To eliminate resume stuffing and ensure candidates actually have hands-on experience, the system implements:
*   **Validated Skills**: Skills listed in the profile's skill section are only allowed to contribute if their name or concept synonyms are found in the candidate's actual job descriptions (`career_history`).
*   **Concept Dictionary**: Standardizes terminology across synonyms for 7 technical dimensions: *Python*, *Retrieval*, *Evaluation*, *Vector DB*, *Production ML*, *Ranking*, and *Recommendation*.

### 2. Multi-Text TF-IDF (Technical Scorer)
The TF-IDF check compares three separate candidate text segments against the Job Description:
*   **Career History** ($60\%$ weight)
*   **Profile Summary & Headline** ($20\%$ weight)
*   **Validated Skills** ($20\%$ weight)
This ensures career descriptions dominate the match rather than simple skill list keyword-stuffing.

### 3. Multi-Factor Modular Scoring Formula

The final score is computed as:

$$\text{Final Score} = \left( \sum_{i} w_i \times S_i \right) \times S_{\text{location}} \times S_{\text{trustworthiness}}$$

#### A. Modular Component Weights ($\sum w_i = 1.0$)
*   **Technical Scorer** ($20\%$ weight): Multi-text TF-IDF similarity.
*   **JD Alignment Scorer** ($35\%$ weight): Evaluates 8 separate conceptual dimensions:
    *   *Python*, *Retrieval*, *Evaluation*, *Vector DB*, *Production ML*, *Ranking*, *Product Engineering*, and *Startup Fit*.
    *   Also scales by alignment to the target experience range of 5–9 years.
*   **Linear Behavioral Scorer** ($10\%$ weight): Weighted average of profile completeness, response speed, recent active login, applications, and GitHub contributions.
*   **Nonlinear Availability Scorer** ($15\%$ weight): Computes hiring probability by applying joint probability multipliers to flags like `open_to_work`, `recruiter_response_rate` (quadratic penalty), and `notice_period_days` (heavy penalty steps if $>90$ days).
*   **Company Quality Scorer** ($10\%$ weight): Classifies company roles into E-commerce/Marketplace, AI Startup, Startup, Research, Product, and IT Services/Consulting. IT-services-only career paths are penalized down to a score of $0.1$.
*   **Growth / Progression Scorer** ($10\%$ weight): Checks chronological career progression, penalizing title velocity inflation (e.g. "Director" with $<4.0$ YoE) and domain switching from non-technical to senior tech roles.

#### B. Location Multiplier
*   $1.0$ for India-based.
*   $0.8$ for foreign-based willing to relocate.
*   $0.3$ for foreign-based unwilling to relocate.

#### C. Trustworthiness Scorer (Honeypot Filter)
A strict boolean check ($1.0$ or $0.0$) looking for chronological and structural resume anomalies:
1.  **Job Duration Mismatch**: A single job duration exceeds total YoE + 0.5.
2.  **Expert Skills with Zero Duration**: Claiming expert level but having 0 duration on all expert skills.
3.  **Skill Contradiction**: Claiming expert/advanced level with $\le 2$ months experience.
4.  **Excessive Expertise**: Claiming $\ge 10$ expert skills with $\le 3.0$ YoE.
5.  **Salary Anomalies**: Expected minimum salary is greater than the maximum.
6.  **Unrealistic Career Progression**: $\ge 3$ senior titles with $\le 2.0$ YoE.
7.  **Future Dates**: Start or end date in the future ($> 2026-06-15$), or job start date after end date.
8.  **Job Overlaps**: $\ge 3$ concurrent full-time jobs.
9.  **Education Incoherence**: Starting work $>12$ years before highest degree completion (when YoE is small).

If any of these triggers, the candidate's score is set to $0.0$, disqualifying them immediately.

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
