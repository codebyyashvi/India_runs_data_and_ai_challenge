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

# Concept Dictionary for matching technical domains
CONCEPTS = {
    "retrieval": [
        "retrieval", "semantic search", "search engine", "vector search", "hybrid retrieval",
        "dense retrieval", "sparse retrieval", "candidate matching", "document retrieval",
        "query expansion", "information retrieval", "rag", "retrieval augmented generation"
    ],
    "recommendation": [
        "recommendation", "personalization", "relevance", "matching", "candidate matching",
        "collaborative filtering", "recommendation system", "recommendation engine",
        "recommendation systems", "recommendation engines", "personalized ranking",
        "relevance system", "relevance systems"
    ],
    "production_ml": [
        "deployment", "serving", "pipeline", "monitoring", "feature store", "real time inference",
        "real-time inference", "model deployment", "inference system", "inference systems",
        "production pipeline", "production pipelines", "mlops", "production ml",
        "production machine learning", "shipped to production", "deployed to production",
        "kubernetes", "docker", "aws", "gcp", "azure", "ci/cd", "scale"
    ],
    "vector_db": [
        "pinecone", "milvus", "weaviate", "qdrant", "faiss", "elasticsearch", "opensearch",
        "chromadb", "chroma", "redis", "pgvector"
    ],
    "evaluation": [
        "ndcg", "mrr", "map", "a/b testing", "ab testing", "evaluation framework",
        "evaluation frameworks", "evaluation metrics", "evaluation metric", "offline evaluation",
        "offline benchmarks", "online evaluation", "precision@k", "recall@k"
    ],
    "ranking": [
        "ranking", "reranking", "re-ranking", "learning to rank", "learning-to-rank",
        "ltr", "ranker", "search ranking", "xgboost", "lightgbm"
    ],
    "python": [
        "python", "pyspark", "numpy", "pandas", "pytorch", "tensorflow", "scikit-learn",
        "keras", "jax", "spacy", "nltk", "fastapi", "flask"
    ]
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
    'cts', 'ey', 'deloitte', 'kpmg', 'pwc', 'infosys bpm', 'ltimindtree', 'genpact', 'wipro technologies'
}

# Tunable weights for modular scorers
SCORER_WEIGHTS = {
    "technical": 0.20,       # TF-IDF Cosine Similarity
    "jd_alignment": 0.35,    # 8-dimensional JD alignment
    "behavioral": 0.10,      # Linear behavioral engagement
    "availability": 0.15,    # Nonlinear hiring availability
    "career_quality": 0.10,  # Company quality classification
    "growth": 0.10           # Career progression and velocity
}

# Weights for the 8 JD alignment dimensions
JD_DIMENSION_WEIGHTS = {
    "python": 0.10,
    "retrieval": 0.20,
    "evaluation": 0.15,
    "vector_db": 0.15,
    "production_ml": 0.15,
    "ranking": 0.15,
    "product_engineering": 0.05,
    "startup_fit": 0.05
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

def check_concept_in_text(concept_key, text):
    if not text:
        return False
    text_lower = text.lower()
    for term in CONCEPTS.get(concept_key, []):
        term_escaped = re.escape(term)
        if re.search(r'\b' + term_escaped + r'\b', text_lower):
            return True
    return False

def count_concept_matches(concept_key, text):
    if not text:
        return 0
    text_lower = text.lower()
    count = 0
    for term in CONCEPTS.get(concept_key, []):
        term_escaped = re.escape(term)
        if re.search(r'\b' + term_escaped + r'\b', text_lower):
            count += 1
    return count

def get_validated_skills(cand):
    skills = cand.get('skills', [])
    career_history = cand.get('career_history', [])
    
    career_texts = []
    for job in career_history:
        career_texts.append(job.get('title', ''))
        career_texts.append(job.get('description', ''))
    career_desc_text = " ".join(career_texts).lower()
    
    validated = []
    for skill in skills:
        name = skill.get('name', '').lower()
        name_escaped = re.escape(name)
        
        # Word boundary match
        if re.search(r'\b' + name_escaped + r'\b', career_desc_text):
            validated.append(skill)
        else:
            # Fallback concept synonym check
            found_by_concept = False
            for concept_key, terms in CONCEPTS.items():
                if name in terms:
                    if check_concept_in_text(concept_key, career_desc_text):
                        validated.append(skill)
                        found_by_concept = True
                        break
            # Fallback substring check for longer multi-word skills
            if not found_by_concept and len(name) >= 4 and name in career_desc_text:
                validated.append(skill)
                
    return validated

# 1. Technical Scorer (Multi-text TF-IDF)
def compute_technical_tfidf(cand_career_vector, cand_summary_vector, cand_skills_vector, jd_vector):
    career_sim = cosine_similarity_dict(cand_career_vector, jd_vector)
    summary_sim = cosine_similarity_dict(cand_summary_vector, jd_vector)
    skills_sim = cosine_similarity_dict(cand_skills_vector, jd_vector)
    
    # 0.6 career similarity, 0.2 summary, 0.2 skills
    return 0.6 * career_sim + 0.2 * summary_sim + 0.2 * skills_sim

# 2. JD Alignment Scorer (8 Dimensions)
def compute_jd_alignment(cand, validated_skills):
    profile = cand.get('profile', {})
    career_history = cand.get('career_history', [])
    summary = profile.get('summary', '')
    headline = profile.get('headline', '')
    
    career_texts = []
    for job in career_history:
        career_texts.append(job.get('title', ''))
        career_texts.append(job.get('description', ''))
    career_desc_text = " ".join(career_texts).lower()
    summary_text = f"{headline} {summary}".lower()
    
    v_skills_lower = [s.get('name', '').lower() for s in validated_skills]
    
    # Dimension 1: Python
    python_score = 0.1
    python_skill = next((s for s in validated_skills if s.get('name', '').lower() == 'python'), None)
    if python_skill:
        prof = python_skill.get('proficiency', '').lower()
        python_score = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.6, "beginner": 0.4}.get(prof, 0.4)
    elif "python" in career_desc_text or "python" in summary_text:
        python_score = 0.4
        
    # Dimension 2: Retrieval
    retrieval_matches = count_concept_matches("retrieval", career_desc_text)
    has_retrieval_skill = any(s in CONCEPTS["retrieval"] for s in v_skills_lower)
    retrieval_score = min(1.0, 0.3 * retrieval_matches + 0.4 * int(has_retrieval_skill))
    
    # Dimension 3: Evaluation
    eval_matches = count_concept_matches("evaluation", career_desc_text)
    has_eval_skill = any(s in CONCEPTS["evaluation"] for s in v_skills_lower)
    eval_score = min(1.0, 0.4 * eval_matches + 0.4 * int(has_eval_skill))
    
    # Dimension 4: Vector DB
    vdb_matches = count_concept_matches("vector_db", career_desc_text)
    has_vdb_skill = any(s in CONCEPTS["vector_db"] for s in v_skills_lower)
    vdb_score = min(1.0, 0.4 * vdb_matches + 0.4 * int(has_vdb_skill))
    
    # Dimension 5: Production ML
    prod_matches = count_concept_matches("production_ml", career_desc_text)
    has_prod_skill = any(s in CONCEPTS["production_ml"] for s in v_skills_lower)
    prod_score = min(1.0, 0.3 * prod_matches + 0.3 * int(has_prod_skill))
    
    # Dimension 6: Ranking
    ranking_matches = count_concept_matches("ranking", career_desc_text)
    has_ranking_skill = any(s in CONCEPTS["ranking"] for s in v_skills_lower)
    ranking_score = min(1.0, 0.4 * ranking_matches + 0.4 * int(has_ranking_skill))
    
    # Dimension 7: Product Engineering
    # Calculate product companies ratio
    total_months = sum(j.get('duration_months', 0) for j in career_history)
    product_months = 0
    for job in career_history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        is_service = any(sc in company for sc in SERVICE_COMPANIES) or any(k in industry for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm"])
        if not is_service:
            product_months += job.get('duration_months', 0)
    product_ratio = product_months / max(1, total_months)
    delivery_matches = sum(1 for term in ["shipped", "deployed", "scaled", "production", "user", "feature"] if re.search(r'\b' + term + r'\b', career_desc_text))
    delivery_score = min(1.0, delivery_matches / 3.0)
    product_eng_score = 0.7 * product_ratio + 0.3 * delivery_score
    
    # Dimension 8: Startup Fit
    startup_months = 0
    for job in career_history:
        size = job.get('company_size', '')
        if size in ["1-10", "11-50", "51-200", "201-500"]:
            startup_months += job.get('duration_months', 0)
    startup_ratio = startup_months / max(1, total_months)
    mindset_matches = sum(1 for term in ["scrappy", "founding", "startup", "speed", "ownership", "early"] if re.search(r'\b' + term + r'\b', career_desc_text + " " + summary_text))
    mindset_score = min(1.0, mindset_matches / 2.0)
    startup_fit_score = 0.7 * startup_ratio + 0.3 * mindset_score
    
    # Composite JD Alignment
    score = (
        JD_DIMENSION_WEIGHTS["python"] * python_score +
        JD_DIMENSION_WEIGHTS["retrieval"] * retrieval_score +
        JD_DIMENSION_WEIGHTS["evaluation"] * eval_score +
        JD_DIMENSION_WEIGHTS["vector_db"] * vdb_score +
        JD_DIMENSION_WEIGHTS["production_ml"] * prod_score +
        JD_DIMENSION_WEIGHTS["ranking"] * ranking_score +
        JD_DIMENSION_WEIGHTS["product_engineering"] * product_eng_score +
        JD_DIMENSION_WEIGHTS["startup_fit"] * startup_fit_score
    )
    
    # Experience band scoring (target: 5-9 years)
    yoe = profile.get('years_of_experience', 0.0)
    if 5.0 <= yoe <= 9.0:
        exp_mult = 1.0
    elif 4.0 <= yoe <= 10.0:
        exp_mult = 0.8
    elif 3.0 <= yoe <= 12.0:
        exp_mult = 0.6
    else:
        exp_mult = 0.4
        
    return score * exp_mult, {
        "jd_python": python_score,
        "jd_retrieval": retrieval_score,
        "jd_evaluation": eval_score,
        "jd_vector_db": vdb_score,
        "jd_production_ml": prod_score,
        "jd_ranking": ranking_score,
        "jd_product_eng": product_eng_score,
        "jd_startup_fit": startup_fit_score
    }

# 3. Behavioral Scorer (Linear)
def compute_linear_behavioral(cand):
    signals = cand.get('redrob_signals', {})
    
    profile_complete = signals.get('profile_completeness_score', 0.0) / 100.0
    resp_rate = signals.get('recruiter_response_rate', 0.0)
    
    avg_time = signals.get('avg_response_time_hours', 0.0)
    time_score = max(0.0, 1.0 - avg_time / 168.0) # 0 if > 1 week
    
    completion_rate = signals.get('interview_completion_rate', 0.0)
    
    last_active = signals.get('last_active_date', '')
    parsed_active = parse_date(last_active)
    if parsed_active:
        days = (datetime(2026, 6, 15) - parsed_active).days
        days = max(0, days)
        recency_score = max(0.0, 1.0 - days / 180.0) # 0 if > 6 months
    else:
        recency_score = 0.5
        
    apps = signals.get('applications_submitted_30d', 0)
    apps_score = min(1.0, apps / 10.0)
    
    git_score = signals.get('github_activity_score', -1)
    git_score = git_score / 100.0 if git_score >= 0 else 0.5
    
    return (0.15 * profile_complete + 
            0.20 * resp_rate + 
            0.15 * time_score + 
            0.15 * completion_rate + 
            0.15 * recency_score + 
            0.10 * apps_score + 
            0.10 * git_score)

# 4. Availability Scorer (Nonlinear Hiring Probability)
def compute_nonlinear_availability(cand):
    signals = cand.get('redrob_signals', {})
    
    open_to_work = signals.get('open_to_work_flag', False)
    otw_mult = 1.0 if open_to_work else 0.4
    
    resp_rate = signals.get('recruiter_response_rate', 0.0)
    resp_mult = resp_rate ** 2  # quadratic penalty for low response rates
    
    notice = signals.get('notice_period_days', 0)
    if notice <= 30:
        notice_mult = 1.0
    elif notice <= 60:
        notice_mult = 1.0 - 0.2 * (notice - 30) / 30.0
    elif notice <= 90:
        notice_mult = 0.8 - 0.3 * (notice - 60) / 30.0
    else:
        notice_mult = max(0.05, 0.5 - 0.4 * (notice - 90) / 90.0)
        
    last_active = signals.get('last_active_date', '')
    parsed_active = parse_date(last_active)
    if parsed_active:
        days = (datetime(2026, 6, 15) - parsed_active).days
        days = max(0, days)
        if days <= 7:
            recency_mult = 1.0
        else:
            recency_mult = math.exp(-0.01 * (days - 7))
            recency_mult = max(0.1, recency_mult)
    else:
        recency_mult = 0.5
        
    avg_time = signals.get('avg_response_time_hours', 0.0)
    speed_mult = 1.0 / (1.0 + (avg_time / 12.0) ** 1.5)
    
    completion = signals.get('interview_completion_rate', 0.0)
    completion_mult = completion ** 2
    
    return otw_mult * resp_mult * notice_mult * recency_mult * speed_mult * completion_mult

# 5. Company Quality Scorer (Multi-class Classification)
def compute_company_quality(cand):
    history = cand.get('career_history', [])
    if not history:
        return 0.5
        
    durations = []
    scores = []
    product_months = 0
    
    for job in history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        desc = job.get('description', '').lower()
        size = job.get('company_size', '')
        duration = job.get('duration_months', 0)
        
        is_service = False
        consulting_keywords = [
            "it services", "information technology & services", "management consulting", 
            "consulting", "services", "system integrator", "outsourcing", "bpm", "staffing"
        ]
        if any(sc in company for sc in SERVICE_COMPANIES) or any(k in industry for k in consulting_keywords):
            is_service = True
            
        if is_service:
            scores.append(0.1)
            durations.append(duration)
            continue
            
        # Classify product, startup, marketplace, research, etc.
        pref_keywords = ["marketplace", "search", "recruitment", "hr tech", "hrtech", "talent", "hiring", "job portal", "ecommerce", "e-commerce", "retail"]
        is_pref = any(k in company or k in desc for k in pref_keywords) or any(k in industry for k in ["e-commerce", "retail", "internet"])
        
        is_research = any(k in company or k in industry or k in desc for k in ["research", "lab", "university", "institute", "academia", "r&d"])
        is_startup = size in ["1-10", "11-50", "51-200", "201-500"]
        is_ai_startup = is_startup and any(k in company or k in desc or k in industry for k in ["ai", "artificial intelligence", "machine learning", "deep learning", "nlp", "llm"])
        
        product_months += duration
        
        if is_pref or is_ai_startup:
            scores.append(1.0)
        elif is_startup:
            scores.append(0.9)
        elif is_research:
            has_prod = any(k in desc for k in ["production", "shipped", "deployed", "scaled"])
            scores.append(0.7 if has_prod else 0.3)
        else:
            scores.append(0.8) # general product company
            
        durations.append(duration)
        
    total_months = sum(durations)
    if total_months == 0:
        return 0.5
        
    if product_months == 0:
        return 0.1
        
    # Duration-weighted average score
    weighted_sum = sum(score * dur for score, dur in zip(scores, durations))
    return weighted_sum / total_months

# 6. Growth Scorer (Role Progression & Velocity)
def compute_growth_score(cand):
    history = cand.get('career_history', [])
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    
    if not history:
        return 0.5
        
    sorted_history = sorted(history, key=lambda x: x.get('start_date', ''))
    growth_score = 1.0
    
    # 1. Early title-chasing detection
    leadership_titles = ["director", "head", "vp", "chief", "cto", "cio", "president", "architect", "principal"]
    has_early_leadership = False
    for job in sorted_history:
        title_lower = job.get('title', '').lower()
        if yoe <= 4.0 and any(w in title_lower for w in leadership_titles):
            has_early_leadership = True
            break
    if has_early_leadership:
        growth_score -= 0.4
        
    # 2. Erratic domain switching
    non_tech_keywords = ["marketing", "sales", "hr", "recruiter", "operations", "finance", "accounting", "social media", "business development", "support"]
    tech_keywords = ["engineer", "developer", "scientist", "ml", "ai", "data", "software"]
    first_non_tech_idx = -1
    last_tech_idx = -1
    for idx, job in enumerate(sorted_history):
        title_lower = job.get('title', '').lower()
        is_non_tech = any(w in title_lower for w in non_tech_keywords)
        is_tech = any(w in title_lower for w in tech_keywords)
        if is_non_tech and first_non_tech_idx == -1:
            first_non_tech_idx = idx
        if is_tech:
            last_tech_idx = idx
            
    if first_non_tech_idx != -1 and last_tech_idx != -1 and first_non_tech_idx < last_tech_idx:
        growth_score -= 0.3
        
    # 3. Job hopping (average tenure < 18 months)
    tenures = [job.get('duration_months', 0) for job in history]
    if tenures:
        avg_tenure = sum(tenures) / len(tenures)
        if avg_tenure < 18.0:
            growth_score -= 0.2
            
    return max(0.1, growth_score)

# 7. Trustworthiness / Timeline Scorer (Timeline Validation & Honeypots)
def compute_trustworthiness(cand):
    cid = cand.get('candidate_id', '')
    if cid in HONEYPOTS:
        return 0.0, "known_honeypot_id"
        
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    skills = cand.get('skills', [])
    career_history = cand.get('career_history', [])
    redrob_signals = cand.get('redrob_signals', {})
    education = cand.get('education', [])
    
    # 1. Job Duration Mismatch
    for job in career_history:
        duration_yrs = job.get('duration_months', 0) / 12.0
        if duration_yrs > yoe + 0.5:
            return 0.0, f"job_duration_mismatch_{job.get('company')}"
            
    # 2. Expert Skills with Zero Duration
    expert_skills = [s for s in skills if s.get('proficiency') == 'expert']
    if expert_skills and all(s.get('duration_months', 0) == 0 for s in expert_skills):
        return 0.0, "expert_skills_zero_duration"
        
    # 3. Skill Contradiction (Expert/Advanced with <= 2 months experience)
    for skill in skills:
        prof = skill.get('proficiency', '').lower()
        dur = skill.get('duration_months', 0)
        if prof in ['expert', 'advanced'] and 0 < dur <= 2:
            return 0.0, f"skill_contradiction_{skill.get('name')}"
            
    # 4. Excessive Expertise
    expert_count = len(expert_skills)
    if expert_count >= 10 and yoe <= 3.0:
        return 0.0, "excessive_expertise"
        
    # 5. Salary Anomalies (min > max)
    sal = redrob_signals.get('expected_salary_range_inr_lpa', {})
    if sal and sal.get('min', 0) > sal.get('max', 0):
        return 0.0, "salary_anomaly"
        
    # 6. Unrealistic Career Progression
    senior_titles = {'senior', 'lead', 'principal', 'head', 'manager', 'director', 'architect'}
    senior_count = sum(1 for job in career_history if any(w in job.get('title', '').lower() for w in senior_titles))
    if yoe <= 2.0 and senior_count >= 3:
        return 0.0, "unrealistic_career_progression"
        
    # 7. Future Dates or dates where start > end
    baseline = datetime(2026, 6, 15)
    for job in career_history:
        start = parse_date(job.get('start_date'))
        end = parse_date(job.get('end_date'))
        if start and start > baseline:
            return 0.0, "future_job_start_date"
        if end and end > baseline:
            return 0.0, "future_job_end_date"
        if start and end and start > end:
            return 0.0, "job_start_after_end"
            
    # 8. Overlapping current jobs (>= 3 current jobs)
    current_jobs = [j for j in career_history if j.get('is_current')]
    if len(current_jobs) >= 3:
        return 0.0, "excessive_current_jobs"
        
    # 9. Incoherent education end vs first job start
    edu_end_years = [edu.get('end_year') for edu in education if edu.get('end_year')]
    first_job_year = None
    for job in career_history:
        start = parse_date(job.get('start_date'))
        if start:
            if first_job_year is None or start.year < first_job_year:
                first_job_year = start.year
                
    if edu_end_years and first_job_year:
        max_edu_end = max(edu_end_years)
        if max_edu_end - first_job_year > 12 and yoe < 6:
            return 0.0, "education_job_timeline_incoherent"
            
    return 1.0, None

# 8. Location Scorer
def compute_location_score(cand):
    profile = cand.get('profile', {})
    country = profile.get('country', '')
    willing = cand.get('redrob_signals', {}).get('willing_to_relocate', False)
    
    if country.lower() in ['india', 'in'] or country == '':
        return 1.0
    else:
        if willing:
            return 0.8
        else:
            return 0.3

# Fact-Based Reasoning Generator
def generate_reasoning_str(cand, score, scores_dict, validated_skills):
    profile = cand.get('profile', {})
    title = profile.get('current_title', 'AI Engineer')
    yoe = profile.get('years_of_experience', 0.0)
    signals = cand.get('redrob_signals', {})
    
    # Company history description
    history = cand.get('career_history', [])
    has_product = False
    has_consulting = False
    has_startup = False
    for job in history:
        comp = job.get('company', '').lower()
        ind = job.get('industry', '').lower()
        size = job.get('company_size', '')
        is_service = any(sc in comp for sc in SERVICE_COMPANIES) or any(k in ind for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm"])
        if is_service:
            has_consulting = True
        else:
            has_product = True
            if size in ["1-10", "11-50", "51-200", "201-500"]:
                has_startup = True
                
    if has_startup and has_product:
        company_type = "startups and product companies"
    elif has_product and not has_consulting:
        company_type = "product companies"
    elif has_product and has_consulting:
        company_type = "a mix of product and consulting environments"
    else:
        company_type = "consulting services firms"
        
    # Extract validated key technologies
    v_skills_names = [s.get('name', '').lower() for s in validated_skills]
    key_techs = []
    for tech in ["embeddings", "retrieval", "vector databases", "ndcg", "mrr", "map", "milvus", "pinecone", "weaviate", "qdrant", "faiss", "elasticsearch", "ab testing", "mlops", "python"]:
        if any(tech in s for s in v_skills_names):
            key_techs.append(tech)
    if not key_techs:
        key_techs = [s.get('name', '') for s in validated_skills[:2]]
        
    tech_desc = ""
    if key_techs:
        tech_list = key_techs[:3]
        if len(tech_list) > 1:
            tech_desc = f"specializing in {', '.join(tech_list[:-1])} and {tech_list[-1]}"
        else:
            tech_desc = f"specializing in {tech_list[0]}"
    else:
        tech_desc = "applied machine learning"
        
    # First sentence: Core credentials
    sentence1 = f"{yoe:.1f} years of experience as a {title}, with a history of {tech_desc} at {company_type}."
    
    # Second sentence: Behavioral and logistical context
    strengths = []
    concerns = []
    
    resp_rate = signals.get('recruiter_response_rate', 0.0)
    if resp_rate > 0.8:
        strengths.append("excellent recruiter response rate")
    if signals.get('open_to_work_flag', False):
        strengths.append("active job seeking signals")
        
    notice = signals.get('notice_period_days', 0)
    if notice <= 30:
        strengths.append("immediate availability (sub-30 day notice)")
    elif notice >= 90:
        concerns.append(f"a {notice}-day notice period")
        
    country = profile.get('country', '')
    willing = signals.get('willing_to_relocate', False)
    if country.lower() not in ['india', 'in'] and country != '':
        if willing:
            concerns.append("relocation alignment from abroad")
        else:
            concerns.append("international relocation constraints")
            
    if has_consulting and not has_product:
        concerns.append("consulting services-only career trajectory")
        
    vdb_score = scores_dict.get('jd_vector_db', 0.0)
    if vdb_score < 0.2:
        concerns.append("limited vector database experience")
        
    if strengths and not concerns:
        sentence2 = f" Backed by {', '.join(strengths)}."
    elif concerns and not strengths:
        sentence2 = f" Key concern is {', '.join(concerns)}."
    elif strengths and concerns:
        sentence2 = f" Shows {', '.join(strengths)}, but with {', '.join(concerns)}."
    else:
        sentence2 = " Strong professional profile with matching technical credentials."
        
    if score >= 0.75:
        sentence2 += " Highly recommended candidate for the founding team."
    elif score < 0.45:
        sentence2 += " Included as a filler with adjacent capabilities."
        
    return sentence1 + sentence2

def main():
    parser = argparse.ArgumentParser(description="Multi-Scorer Candidate Ranking System for Redrob Hackathon")
    parser.add_argument("--candidates", type=str, default="candidates.jsonl", help="Path to candidates jsonl or jsonl.gz file")
    parser.add_argument("--out", type=str, default="submission.csv", help="Output path for submission CSV")
    args = parser.parse_args()

    print(f"Step 1: Loading candidates from {args.candidates}...")
    candidates = []
    
    is_gz = args.candidates.endswith('.gz')
    open_func = gzip.open if is_gz else open
    mode = 'rt' if is_gz else 'r'
    
    try:
        with open_func(args.candidates, mode, encoding='utf-8') as f:
            for line in tqdm(f, desc="Reading file"):
                if line.strip():
                    candidates.append(json.loads(line))
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)
        
    n_total = len(candidates)
    print(f"Successfully loaded {n_total} candidates.")

    # We build the text documents for TF-IDF training on all candidate profiles
    print("Step 2: Preparing text documents for TF-IDF fitting...")
    corpus_docs = []
    
    # Store candidate info lists to avoid parsing JSON twice
    candidate_profile_texts = []
    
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
        
        # Get validated skills for this candidate
        val_skills = get_validated_skills(cand)
        skills_text = " ".join([s.get('name', '') for s in val_skills])
        
        # Fit corpus document has all concatenated text
        doc_text = f"{headline} {summary} {history_text} {skills_text}"
        corpus_docs.append(doc_text)
        
        # Store individual transformed parts
        candidate_profile_texts.append({
            'career': history_text,
            'summary': f"{headline} {summary}",
            'skills': skills_text,
            'val_skills': val_skills
        })

    print("Step 3: Fitting TF-IDF Vectorizer...")
    vectorizer = SimpleTfidfVectorizer()
    vectorizer.fit(corpus_docs)
    print(f"Vocabulary size: {len(vectorizer.vocab)} terms.")

    print("Step 4: Vectorizing candidate segments...")
    career_docs = [pt['career'] for pt in candidate_profile_texts]
    summary_docs = [pt['summary'] for pt in candidate_profile_texts]
    skills_docs = [pt['skills'] for pt in candidate_profile_texts]
    
    career_vectors = vectorizer.transform(career_docs)
    summary_vectors = vectorizer.transform(summary_docs)
    skills_vectors = vectorizer.transform(skills_docs)

    # Job Description rich keywords vector
    condensed_jd = "Senior AI Engineer, embeddings-based retrieval systems, sentence-transformers, BGE, E5, vector databases, hybrid search, Pinecone, Weaviate, Qdrant, Milvus, FAISS, NDCG, MRR, MAP, offline evaluation frameworks, Python"
    jd_vector = vectorizer.transform([condensed_jd])[0]

    print("Step 5: Computing modular scores and final rankings...")
    candidate_scores = []

    for i in tqdm(range(n_total), desc="Scoring candidates"):
        cand = candidates[i]
        cid = cand['candidate_id']
        pt = candidate_profile_texts[i]
        val_skills = pt['val_skills']
        
        # 1. Trustworthiness & Honeypot Score
        s_trust, hp_reason = compute_trustworthiness(cand)
        
        # 2. Location Scorer
        s_location = compute_location_score(cand)
        
        # 3. Technical Scorer (Multi-text TF-IDF)
        s_tech = compute_technical_tfidf(career_vectors[i], summary_vectors[i], skills_vectors[i], jd_vector)
        
        # 4. JD Alignment Scorer (8 Dimensions)
        s_jd, jd_details = compute_jd_alignment(cand, val_skills)
        
        # 5. Behavioral Scorer (Linear)
        s_beh = compute_linear_behavioral(cand)
        
        # 6. Availability Scorer (Nonlinear)
        s_avail = compute_nonlinear_availability(cand)
        
        # 7. Company Quality Scorer (Product vs Service)
        s_company = compute_company_quality(cand)
        
        # 8. Growth Scorer (Role Progression & Velocity)
        s_growth = compute_growth_score(cand)
        
        # Compute Weighted Composite Score
        composite_score = (
            SCORER_WEIGHTS["technical"] * s_tech +
            SCORER_WEIGHTS["jd_alignment"] * s_jd +
            SCORER_WEIGHTS["behavioral"] * s_beh +
            SCORER_WEIGHTS["availability"] * s_avail +
            SCORER_WEIGHTS["career_quality"] * s_company +
            SCORER_WEIGHTS["growth"] * s_growth
        )
        
        # Apply strict filters (Multipliers)
        final_score = composite_score * s_location * s_trust
        
        # Collate scores for reasoning generator and debugging
        scores_dict = {
            "composite": final_score,
            **jd_details
        }
        
        candidate_scores.append({
            'candidate_id': cid,
            'cand_obj': cand,
            'score': final_score,
            'scores_dict': scores_dict,
            'val_skills': val_skills
        })

    print("Step 6: Sorting and ranking candidates...")
    # Sort by final score descending, resolve ties by candidate_id ascending
    candidate_scores.sort(key=lambda x: (-x['score'], x['candidate_id']))

    print("Step 7: Writing submission.csv...")
    top_100 = candidate_scores[:100]
    
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write("candidate_id,rank,score,reasoning\n")
        for rank_idx, cand_score in enumerate(top_100, start=1):
            cand = cand_score['cand_obj']
            cid = cand_score['candidate_id']
            score = cand_score['score']
            scores_dict = cand_score['scores_dict']
            val_skills = cand_score['val_skills']
            
            # Generate fact-based, non-templated reasoning
            reasoning = generate_reasoning_str(
                cand=cand,
                score=score,
                scores_dict=scores_dict,
                validated_skills=val_skills
            )
            
            # Escape double quotes for CSV safety
            reasoning_escaped = reasoning.replace('"', '""')
            
            f.write(f'{cid},{rank_idx},{score:.4f},"{reasoning_escaped}"\n')

    print(f"Top 100 submission file generated successfully: {args.out}")

if __name__ == "__main__":
    main()
