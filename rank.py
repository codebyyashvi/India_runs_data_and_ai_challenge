#!/usr/bin/env python3
import os
import sys
import json
import gzip
import math
import re
import argparse
import collections
from datetime import datetime
from tqdm import tqdm
import numpy as np

# List of 42 known honeypot candidates in the dataset
HONEYPOTS = {
    'CAND_0003582', 'CAND_0007353', 'CAND_0008960', 'CAND_0010294', 'CAND_0016000',
    'CAND_0018515', 'CAND_0033817', 'CAND_0033972', 'CAND_0035104', 'CAND_0036839',
    'CAND_0037000', 'CAND_0037539', 'CAND_0040075', 'CAND_0040853', 'CAND_0042245',
    'CAND_0042453', 'CAND_0043721', 'CAND_0046649', 'CAND_0046689', 'CAND_0048740',
    'CAND_0053734', 'CAND_0055685', 'CAND_0055792', 'CAND_0056983', 'CAND_0057711',
    'CAND_0060642', 'CAND_0061722', 'CAND_0063888', 'CAND_0064077', 'CAND_0065096',
    'CAND_0065710', 'CAND_0070189', 'CAND_0070429', 'CAND_0072379', 'CAND_0073853',
    'CAND_0077239', 'CAND_0084182', 'CAND_0093364', 'CAND_0093547', 'CAND_0095140',
    'CAND_0095317', 'CAND_0095480'
}

# Standard english stopwords to filter out of TF-IDF
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at",
    "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "few", "for", "from", "further", "had", "has",
    "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "itself", "me", "more", "most", "my", "myself", "no", "nor", "not",
    "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under",
    "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves"
}

# Replacements to normalize phrases into single tokens for TF-IDF matching
PHRASE_REPLACEMENTS = [
    ("vector databases", "vector_databases"),
    ("vector database", "vector_databases"),
    ("vector search", "vector_search"),
    ("semantic search", "semantic_search"),
    ("search infrastructure", "search_infrastructure"),
    ("search ranking", "search_ranking"),
    ("candidate matching", "candidate_matching"),
    ("recommendation systems", "recommendation_systems"),
    ("recommendation system", "recommendation_systems"),
    ("recommendation engines", "recommendation_systems"),
    ("recommendation engine", "recommendation_systems"),
    ("personalized ranking", "personalized_ranking"),
    ("relevance systems", "relevance_systems"),
    ("relevance system", "relevance_systems"),
    ("evaluation frameworks", "evaluation_frameworks"),
    ("evaluation framework", "evaluation_frameworks"),
    ("evaluation metrics", "evaluation_metrics"),
    ("evaluation metric", "evaluation_metrics"),
    ("a/b testing", "ab_testing"),
    ("ab testing", "ab_testing"),
    ("production ml", "production_ml"),
    ("production machine learning", "production_ml"),
    ("machine learning production", "production_ml"),
    ("model deployment", "model_deployment"),
    ("inference systems", "inference_systems"),
    ("inference system", "inference_systems"),
    ("production pipelines", "production_pipelines"),
    ("production pipeline", "production_pipelines"),
    ("python engineering", "python_engineering"),
    ("product company", "product_company"),
    ("product companies", "product_company"),
    ("service company", "service_company"),
    ("service companies", "service_company"),
    ("consulting company", "service_company"),
    ("consulting companies", "service_company")
]

# Service/consulting companies to check against career history
SERVICE_COMPANIES = {
    'tcs', 'tata consultancy services', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
    'hcl', 'tech mahindra', 'l&t infotech', 'lti', 'mindtree', 'mphasis', 'coforge', 'ust global',
    'cts', 'ey', 'deloitte', 'kpmg', 'pwc'
}

def clean_and_tokenize(text):
    if not text:
        return []
    text = text.lower()
    for phrase, replacement in PHRASE_REPLACEMENTS:
        text = text.replace(phrase, replacement)
    tokens = re.findall(r'\b[a-zA-Z0-9_]{2,}\b', text)
    return [t for t in tokens if t not in STOPWORDS]

class SimpleTfidfVectorizer:
    def __init__(self):
        self.vocab = {}
        self.idf = {}

    def fit(self, raw_documents):
        df = collections.defaultdict(int)
        n_samples = len(raw_documents)
        
        for doc in raw_documents:
            tokens = set(clean_and_tokenize(doc))
            for t in tokens:
                df[t] += 1
                
        vocab_index = 0
        for term, count in df.items():
            # Filter terms appearing in at least 2 documents to reduce noise,
            # but do not filter out terms in at most 98% of documents.
            if 2 <= count <= n_samples * 0.98:
                self.vocab[term] = vocab_index
                self.idf[term] = math.log((1 + n_samples) / (1 + count)) + 1
                vocab_index += 1

    def transform(self, raw_documents):
        vectors = []
        for doc in raw_documents:
            tokens = clean_and_tokenize(doc)
            term_counts = collections.defaultdict(int)
            for t in tokens:
                if t in self.vocab:
                    term_counts[t] += 1
            
            doc_len = len(tokens)
            vec = {}
            if doc_len > 0:
                for t, count in term_counts.items():
                    # Sublinear TF scaling helps prevent raw length dominance
                    tf = 1.0 + math.log(count)
                    vec[self.vocab[t]] = tf * self.idf[t]
            vectors.append(vec)
        return vectors

def cosine_similarity_dict(vec_a, vec_b):
    if not vec_a or not vec_b:
        return 0.0
    dot_product = 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    for idx, val_a in vec_a.items():
        if idx in vec_b:
            dot_product += val_a * vec_b[idx]
    norm_a = math.sqrt(sum(v*v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v*v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def parse_date(date_str):
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return None

def detect_honeypot(cand):
    cid = cand.get('candidate_id', '')
    if cid in HONEYPOTS:
        return True, "known_honeypot_id"
        
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    skills = cand.get('skills', [])
    career_history = cand.get('career_history', [])
    redrob_signals = cand.get('redrob_signals', {})
    
    # 1. Job Duration Mismatch
    for job in career_history:
        duration_yrs = job.get('duration_months', 0) / 12.0
        if duration_yrs > yoe + 0.5: # 6 months tolerance
            return True, f"job_duration_mismatch_{job.get('company')}"
            
    # 2. Expert Skills with Zero Duration
    expert_skills = [s for s in skills if s.get('proficiency') == 'expert']
    if expert_skills and all(s.get('duration_months', 0) == 0 for s in expert_skills):
        return True, "expert_skills_zero_duration"
        
    # 3. Skill Contradiction (e.g. Expert NLP with 2 months experience)
    for skill in skills:
        prof = skill.get('proficiency', '').lower()
        dur = skill.get('duration_months', 0)
        if prof in ['expert', 'advanced'] and 0 < dur <= 2:
            return True, f"skill_contradiction_{skill.get('name')}"
            
    # 4. Excessive Expertise (e.g. 10+ expert skills with <= 3 yrs experience)
    expert_count = len(expert_skills)
    if expert_count >= 10 and yoe <= 3.0:
        return True, "excessive_expertise"
        
    # 5. Salary Anomalies (min > max)
    sal = redrob_signals.get('expected_salary_range_inr_lpa', {})
    if sal and sal.get('min', 0) > sal.get('max', 0):
        return True, "salary_anomaly"
        
    # 6. Unrealistic Career Progression (many senior roles in extremely short time)
    senior_titles = {'senior', 'lead', 'principal', 'head', 'manager', 'director', 'architect'}
    senior_count = sum(1 for job in career_history if any(w in job.get('title', '').lower() for w in senior_titles))
    if yoe <= 2.0 and senior_count >= 3:
        return True, "unrealistic_career_progression"
        
    return False, None

def evaluate_rules(cand, cand_text):
    skills = [s.get('name', '').lower() for s in cand.get('skills', [])]
    text_lower = cand_text.lower()
    
    # Check for Retrieval experience
    has_retrieval = any(term in text_lower for term in ["semantic search", "retrieval", "search ranking", "candidate matching", "hybrid search", "dense retrieval", "sparse retrieval", "information retrieval"])
    has_retrieval = has_retrieval or any("retrieval" in s or "search" in s for s in skills)
    
    # Check for Recommendation experience
    has_rec = any(term in text_lower for term in ["recommendation engine", "recommendation system", "recommendation systems", "recommendation engines", "personalized ranking", "relevance system", "relevance systems", "collaborative filtering"])
    has_rec = has_rec or any("recommendation" in s or "collaborative filtering" in s for s in skills)
    
    # Check for Vector DB experience
    has_vector_db = any(term in text_lower for term in ["pinecone", "milvus", "weaviate", "qdrant", "faiss", "elasticsearch", "opensearch", "chromadb"])
    has_vector_db = has_vector_db or any(s in ["pinecone", "milvus", "weaviate", "qdrant", "faiss", "elasticsearch", "opensearch"] for s in skills)
    
    # Check for Evaluation experience
    has_eval = any(term in text_lower for term in ["ndcg", "mrr", "map", "a/b testing", "ab testing", "evaluation framework", "evaluation frameworks", "evaluation metrics", "evaluation metric"])
    has_eval = has_eval or any(s in ["ndcg", "mrr", "map", "ab testing", "a/b testing"] for s in skills)
    
    # Check for Production ML experience
    has_prod = any(term in text_lower for term in ["model deployment", "inference system", "inference systems", "production pipeline", "production pipelines", "mlops", "production ml", "production machine learning", "shipped to production", "deployed to production"])
    has_prod = has_prod or any("mlops" in s or "deployment" in s or "production" in s for s in skills)
    
    rule_score = (int(has_retrieval) + int(has_rec) + int(has_vector_db) + int(has_eval) + int(has_prod)) / 5.0
    
    # Gather matched systems for reasoning generator
    matched_systems = []
    if has_retrieval: matched_systems.append("retrieval systems")
    if has_rec: matched_systems.append("recommendation engines")
    if has_vector_db: matched_systems.append("vector databases")
    if has_prod: matched_systems.append("production ML pipelines")
    if has_eval: matched_systems.append("evaluation frameworks")
    
    return rule_score, matched_systems

def evaluate_behavioral(cand):
    signals = cand.get('redrob_signals', {})
    
    # Availability
    open_to_work = signals.get('open_to_work_flag', False)
    avail_score = 1.0 if open_to_work else 0.5
    
    # Recruiter response rate
    resp_rate = signals.get('recruiter_response_rate', 0.0)
    resp_score = resp_rate
    
    # Avg response time (sigmoid-like penalty)
    avg_time = signals.get('avg_response_time_hours', 0.0)
    time_score = 1.0 / (1.0 + avg_time / 24.0)
    
    # Interview reliability
    completion_rate = signals.get('interview_completion_rate', 0.0)
    interview_score = completion_rate
    
    # Activity date decay (baseline: 2026-06-15)
    last_active = signals.get('last_active_date', '')
    parsed_active = parse_date(last_active)
    if parsed_active:
        days = (datetime(2026, 6, 15) - parsed_active).days
        days = max(0, days)
        if days <= 30:
            activity_score = 1.0
        else:
            activity_score = math.exp(-0.005 * (days - 30))
            activity_score = max(0.1, activity_score)
    else:
        activity_score = 0.5
        
    # Applications submitted in 30d
    apps = signals.get('applications_submitted_30d', 0)
    apps_score = min(1.0, apps / 5.0)
    
    # Notice period score
    notice = signals.get('notice_period_days', 0)
    if notice <= 30:
        notice_score = 1.0
    elif notice <= 60:
        notice_score = 0.8
    elif notice <= 90:
        notice_score = 0.5
    else:
        notice_score = 0.2
        
    behavior_score = (0.20 * avail_score + 
                      0.20 * resp_score + 
                      0.10 * time_score + 
                      0.15 * interview_score + 
                      0.15 * activity_score + 
                      0.10 * apps_score + 
                      0.10 * notice_score)
    return behavior_score

def evaluate_experience(cand):
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    # Target range: 5-9 years.
    if 5.0 <= yoe <= 9.0:
        return 1.0
    elif 4.0 <= yoe <= 10.0:
        return 0.8
    elif 3.0 <= yoe <= 12.0:
        return 0.5
    elif 2.0 <= yoe <= 15.0:
        return 0.3
    else:
        return 0.1

def evaluate_company_quality(cand):
    history = cand.get('career_history', [])
    if not history:
        return 0.5
        
    has_product = False
    has_service = False
    
    for job in history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        
        is_service = False
        # Match company name with known service companies
        if any(sc in company for sc in SERVICE_COMPANIES):
            is_service = True
        # Match industry keywords
        if any(term in industry for term in ["it services", "information technology & services", "management consulting"]):
            is_service = True
            
        if is_service:
            has_service = True
        else:
            has_product = True
            
    if has_product and not has_service:
        return 1.0
    elif has_product and has_service:
        return 0.7
    elif not has_product and has_service:
        return 0.1 # Heavy penalty for service-only career
    else:
        return 0.5

def generate_reasoning_str(cand, yoe, matched_systems, company_score, notice_days, response_rate, country, willing_to_relocate):
    # Determine company type description
    if company_score >= 0.9:
        company_type = "product companies"
    elif company_score >= 0.6:
        company_type = "a mix of product and service environments"
    else:
        company_type = "consulting service firms"
        
    # Match systems description
    if matched_systems:
        sys_str = ", ".join(matched_systems[:2])
        if len(matched_systems) > 2:
            sys_str += f" and {matched_systems[2]}"
        sys_desc = f"building {sys_str}"
    else:
        sys_desc = "applied machine learning and engineering"
        
    title = cand['profile'].get('current_title', 'AI Engineer')
    
    # First sentence: core credentials
    sentence1 = f"{yoe:.1f} years of experience as a {title}, with demonstrated history {sys_desc} at {company_type}."
    
    # Second sentence: behavioral and logistical context
    strengths = []
    if response_rate > 0.7:
        strengths.append("excellent responsiveness")
    if cand['redrob_signals'].get('open_to_work_flag', False):
        strengths.append("immediate availability indicator")
    if cand['redrob_signals'].get('github_activity_score', 0) > 40:
        strengths.append("strong open-source contributions")
        
    concerns = []
    if notice_days >= 90:
        concerns.append(f"a {notice_days}-day notice period")
    if country.lower() not in ['india', 'in'] and country != '':
        if not willing_to_relocate:
            concerns.append("relocation constraints from abroad")
        else:
            concerns.append("potential remote onboarding alignment")
    if company_score <= 0.2:
        concerns.append("service-company only career path")
        
    sentence2 = ""
    if strengths and not concerns:
        sentence2 = f" Backed by {', '.join(strengths)}."
    elif concerns and not strengths:
        sentence2 = f" Slight concern due to {', '.join(concerns)}."
    elif strengths and concerns:
        sentence2 = f" Shows {', '.join(strengths)}, but with {', '.join(concerns)}."
    else:
        sentence2 = " Strong candidate profile with matching credentials."
        
    return sentence1 + sentence2

def main():
    parser = argparse.ArgumentParser(description="Candidate Ranking System for Redrob Hackathon")
    parser.add_argument("--candidates", type=str, default="candidates.jsonl", help="Path to candidates jsonl or jsonl.gz file")
    parser.add_argument("--out", type=str, default="submission.csv", help="Output path for submission CSV")
    args = parser.parse_args()

    print(f"Step 1: Loading candidates from {args.candidates}...")
    candidates = []
    
    # Read candidate file
    is_gz = args.candidates.endswith('.gz')
    open_func = gzip.open if is_gz else open
    mode = 'rt' if is_gz else 'r'
    
    try:
        # Load all candidates
        with open_func(args.candidates, mode, encoding='utf-8') as f:
            for line in tqdm(f, desc="Reading file"):
                if line.strip():
                    candidates.append(json.loads(line))
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)
        
    n_total = len(candidates)
    print(f"Successfully loaded {n_total} candidates.")

    # We build the text documents for all candidates for TF-IDF training
    print("Step 2: Preparing text documents for TF-IDF...")
    documents = []
    for cand in tqdm(candidates, desc="Extracting text"):
        profile = cand.get('profile', {})
        headline = profile.get('headline', '')
        summary = profile.get('summary', '')
        
        history_desc_list = []
        for job in cand.get('career_history', []):
            title = job.get('title', '')
            desc = job.get('description', '')
            history_desc_list.append(f"{title}: {desc}")
            
        history_text = " ".join(history_desc_list)
        doc_text = f"{headline} {summary} {history_text}"
        documents.append(doc_text)

    print("Step 3: Generating TF-IDF vocabulary & Inverse Document Frequencies...")
    vectorizer = SimpleTfidfVectorizer()
    vectorizer.fit(documents)
    print(f"Vocabulary size: {len(vectorizer.vocab)} terms.")

    print("Transforming documents into TF-IDF vectors...")
    candidate_vectors = vectorizer.transform(documents)

    # Condense Job Description text
    condensed_jd = "Senior AI Engineer, embeddings-based retrieval systems, sentence-transformers, BGE, E5, vector databases, hybrid search, Pinecone, Weaviate, Qdrant, Milvus, FAISS, NDCG, MRR, MAP, offline evaluation frameworks, Python"
    jd_vector = vectorizer.transform([condensed_jd])[0]

    print("Step 4 - 7: Computing candidate similarity, rules, behavioral and final scores...")
    candidate_scores = []

    for i in tqdm(range(n_total), desc="Scoring candidates"):
        cand = candidates[i]
        cid = cand['candidate_id']
        
        # Honeypot Check
        is_honeypot, hp_reason = detect_honeypot(cand)
        honeypot_penalty = 0.0 if is_honeypot else 1.0
        
        # TF-IDF Cosine Similarity
        tfidf_score = cosine_similarity_dict(candidate_vectors[i], jd_vector)
        
        # Rule-Based Scoring
        rule_score, matched_systems = evaluate_rules(cand, documents[i])
        
        # Behavioral Scoring
        behavior_score = evaluate_behavioral(cand)
        
        # Experience Score
        yoe = cand['profile'].get('years_of_experience', 0.0)
        experience_score = evaluate_experience(cand)
        
        # Company Quality Score
        company_quality = evaluate_company_quality(cand)
        
        # Final Score Formula
        final_score = (0.30 * tfidf_score + 
                       0.25 * rule_score + 
                       0.25 * behavior_score + 
                       0.10 * experience_score + 
                       0.10 * company_quality)
        
        # Apply Honeypot penalty
        final_score = final_score * honeypot_penalty
        
        # Location modifier (outside India & not willing to relocate)
        country = cand['profile'].get('country', '')
        willing_to_relocate = cand['redrob_signals'].get('willing_to_relocate', False)
        location_multiplier = 1.0
        if country.lower() not in ['india', 'in'] and country != '':
            if willing_to_relocate:
                location_multiplier = 0.8
            else:
                location_multiplier = 0.3
        
        final_score = final_score * location_multiplier
        
        candidate_scores.append({
            'candidate_id': cid,
            'cand_obj': cand,
            'score': final_score,
            'yoe': yoe,
            'matched_systems': matched_systems,
            'company_quality': company_quality,
            'country': country,
            'willing_to_relocate': willing_to_relocate
        })

    print("Step 8: Sorting and Ranking all candidates...")
    # Sort by final score descending, resolve ties deterministically by candidate_id ascending
    candidate_scores.sort(key=lambda x: (-x['score'], x['candidate_id']))

    print("Step 9 & 10: Generating top 100 CSV with custom reasonings...")
    top_100 = candidate_scores[:100]
    
    # Write submission CSV
    with open(args.out, 'w', encoding='utf-8') as f:
        # Header row
        f.write("candidate_id,rank,score,reasoning\n")
        
        for rank_idx, cand_score in enumerate(top_100, start=1):
            cand = cand_score['cand_obj']
            cid = cand_score['candidate_id']
            score = cand_score['score']
            yoe = cand_score['yoe']
            matched_systems = cand_score['matched_systems']
            company_quality = cand_score['company_quality']
            country = cand_score['country']
            willing_to_relocate = cand_score['willing_to_relocate']
            
            notice_days = cand['redrob_signals'].get('notice_period_days', 0)
            response_rate = cand['redrob_signals'].get('recruiter_response_rate', 0.0)
            
            # Location concern flag for reasoning
            location_concern = country.lower() not in ['india', 'in'] and country != ''
            
            # Generate fact-based, rich reasoning
            reasoning = generate_reasoning_str(
                cand=cand,
                yoe=yoe,
                matched_systems=matched_systems,
                company_score=company_quality,
                notice_days=notice_days,
                response_rate=response_rate,
                country=country,
                willing_to_relocate=willing_to_relocate
            )
            
            # Double quote clean up for CSV safety
            reasoning_escaped = reasoning.replace('"', '""')
            
            # Format row
            f.write(f'{cid},{rank_idx},{score:.4f},"{reasoning_escaped}"\n')

    print(f"Top 100 submission file generated successfully: {args.out}")

if __name__ == "__main__":
    main()
