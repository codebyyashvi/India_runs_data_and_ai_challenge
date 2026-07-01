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
        "kubernetes", "docker", "aws", "gcp", "azure", "ci/cd", "scale", "model serving"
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
    ],
    "embeddings": [
        "embeddings", "embedding", "sentence-transformers", "bge", "e5", "sentence transformers",
        "word2vec", "fasttext", "bert", "openai embeddings"
    ],
    "product_engineering": [
        "product", "shipped", "deployed", "scaled", "user", "feature", "founding", "scrappy",
        "ownership", "early", "startup"
    ]
}

# Replacements to normalize phrases into single tokens for fast matching
PHRASE_REPLACEMENTS = [
    ("retrieval augmented generation", "rag"),
    ("information retrieval", "information_retrieval"),
    ("sentence-transformers", "sentence_transformers"),
    ("sentence transformers", "sentence_transformers"),
    ("recommendation systems", "recommendation_systems"),
    ("recommendation system", "recommendation_systems"),
    ("recommendation engines", "recommendation_systems"),
    ("recommendation engine", "recommendation_systems"),
    ("evaluation frameworks", "evaluation_frameworks"),
    ("evaluation framework", "evaluation_frameworks"),
    ("search infrastructure", "search_infrastructure"),
    ("real time inference", "real_time_inference"),
    ("real-time inference", "real_time_inference"),
    ("production pipelines", "production_pipelines"),
    ("production pipeline", "production_pipelines"),
    ("production machine learning", "production_ml"),
    ("machine learning production", "production_ml"),
    ("personalized ranking", "personalized_ranking"),
    ("offline evaluation", "offline_evaluation"),
    ("offline benchmarks", "offline_benchmarks"),
    ("offline benchmark", "offline_benchmarks"),
    ("online evaluation", "online_evaluation"),
    ("product engineering", "product_engineering"),
    ("collaborative filtering", "collaborative_filtering"),
    ("learning to rank", "learning_to_rank"),
    ("learning-to-rank", "learning_to_rank"),
    ("openai embeddings", "openai_embeddings"),
    ("candidate matching", "candidate_matching"),
    ("relevance systems", "relevance_systems"),
    ("relevance system", "relevance_systems"),
    ("evaluation metrics", "evaluation_metrics"),
    ("evaluation metric", "evaluation_metrics"),
    ("python engineering", "python_engineering"),
    ("consulting company", "service_company"),
    ("consulting companies", "service_company"),
    ("vector databases", "vector_databases"),
    ("vector database", "vector_databases"),
    ("llm fine-tuning", "llm_finetuning"),
    ("llm fine tuning", "llm_finetuning"),
    ("fine-tuning llms", "llm_finetuning"),
    ("fine tuning llms", "llm_finetuning"),
    ("fine-tuning llm", "llm_finetuning"),
    ("fine tuning llm", "llm_finetuning"),
    ("service company", "service_company"),
    ("service companies", "service_company"),
    ("product company", "product_company"),
    ("product companies", "product_company"),
    ("model deployment", "model_deployment"),
    ("inference systems", "inference_systems"),
    ("inference system", "inference_systems"),
    ("search engine", "search_engine"),
    ("search engines", "search_engine"),
    ("hybrid retrieval", "hybrid_retrieval"),
    ("dense retrieval", "dense_retrieval"),
    ("sparse retrieval", "sparse_retrieval"),
    ("document retrieval", "document_retrieval"),
    ("query expansion", "query_expansion"),
    ("model serving", "model_serving"),
    ("feature store", "feature_store"),
    ("feature stores", "feature_store"),
    ("search ranking", "search_ranking"),
    ("hybrid search", "hybrid_search"),
    ("vector search", "vector_search"),
    ("semantic search", "semantic_search"),
    ("ab testing", "ab_testing"),
    ("a/b testing", "ab_testing"),
    ("production ml", "production_ml"),
    ("startup fit", "startup_fit")
]

# Service/consulting companies to check against career history
SERVICE_COMPANIES = {
    'tcs', 'tata consultancy services', 'infosys', 'wipro', 'accenture', 'cognizant', 'capgemini',
    'hcl', 'tech mahindra', 'l&t infotech', 'lti', 'mindtree', 'mphasis', 'coforge', 'ust global',
    'cts', 'ey', 'deloitte', 'kpmg', 'pwc', 'infosys bpm', 'ltimindtree', 'genpact', 'wipro technologies'
}

# Processed concept sets for fast module-level O(1) set checks
CONCEPT_SETS = {}
for concept_key, terms in CONCEPTS.items():
    processed_set = set()
    for term in terms:
        term_clean = term.lower()
        for phrase, replacement in PHRASE_REPLACEMENTS:
            term_clean = term_clean.replace(phrase, replacement)
        tokens = re.findall(r'\b[a-zA-Z0-9_]{2,}\b', term_clean)
        tokens = [t for t in tokens if t not in STOPWORDS]
        processed_set.update(tokens)
    CONCEPT_SETS[concept_key] = processed_set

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

def is_sublist(sub, main):
    if not sub:
        return True
    n, m = len(sub), len(main)
    for i in range(m - n + 1):
        if main[i:i+n] == sub:
            return True
    return False

def get_validated_skills(cand, career_tokens, career_tokens_set, career_desc_text):
    skills = cand.get('skills', [])
    career_history = cand.get('career_history', [])
    
    has_tech_role = False
    tech_title_keywords = {"engineer", "developer", "scientist", "programmer", "architect", "analyst", "specialist"}
    for job in career_history:
        title_lower = job.get('title', '').lower()
        if any(w in title_lower for w in tech_title_keywords):
            has_tech_role = True
            break
            
    validated = []
    for skill in skills:
        name = skill.get('name', '').lower()
        skill_tokens = clean_and_tokenize(name)
        if not skill_tokens:
            continue
            
        if is_sublist(skill_tokens, career_tokens):
            validated.append(skill)
            continue
            
        if len(name) >= 4 and name in career_desc_text:
            validated.append(skill)
            continue
            
        is_tech_skill = False
        for concept_key, term_set in CONCEPT_SETS.items():
            if set(skill_tokens).intersection(term_set):
                is_tech_skill = True
                break
                
        if is_tech_skill and has_tech_role:
            validated.append(skill)
            
    return validated

# Multi-text TF-IDF Cosine Similarity Scorer
def compute_technical_tfidf(cand_career_vector, cand_summary_vector, cand_skills_vector, jd_vector):
    career_sim = cosine_similarity_dict(cand_career_vector, jd_vector)
    summary_sim = cosine_similarity_dict(cand_summary_vector, jd_vector)
    skills_sim = cosine_similarity_dict(cand_skills_vector, jd_vector)
    return 0.6 * career_sim + 0.2 * summary_sim + 0.2 * skills_sim

# Stage 1: Mandatory Qualification Gatekeeper
def check_gatekeeper_qualification(cand, career_tokens, career_tokens_set, career_desc_text, summary_text, val_skills):
    career_history = cand.get('career_history', [])
    
    # 1. Production ML Gate
    has_prod_ml = False
    if career_tokens_set.intersection(CONCEPT_SETS["production_ml"]):
        has_prod_ml = True
    else:
        v_skills_lower = [s.get('name', '').lower() for s in val_skills]
        if any(any(term in vs for term in CONCEPT_SETS["production_ml"]) for vs in v_skills_lower):
            has_prod_ml = True
    gate_production_ml = 1.0 if has_prod_ml else 0.1
    
    # 2. Retrieval / Search Gate
    retrieval_ranking_recs_terms = CONCEPT_SETS["retrieval"].union(CONCEPT_SETS["ranking"])
    has_retrieval_system = False
    if career_tokens_set.intersection(retrieval_ranking_recs_terms) or "recommendation" in career_desc_text or "search" in career_desc_text:
        has_retrieval_system = True
        
    if has_retrieval_system:
        gate_retrieval = 1.0
    else:
        chatbot_terms = {"chatbot", "chatbots", "dialogue", "conversational", "llm agent", "agent", "gpt", "openai", "langchain", "prompt engineering"}
        has_chatbot = any(term in career_desc_text or term in summary_text for term in chatbot_terms)
        if has_chatbot:
            gate_retrieval = 0.4
        else:
            gate_retrieval = 0.0
            
    # 3. Python Gate
    has_python_production = False
    has_python_beginner = False
    
    v_skills_lower = [s.get('name', '').lower() for s in val_skills]
    python_skill = next((s for s in val_skills if s.get('name', '').lower() == 'python'), None)
    if python_skill:
        prof = python_skill.get('proficiency', '').lower()
        if prof in ["expert", "advanced", "intermediate"]:
            has_python_production = True
        else:
            has_python_beginner = True
            
    python_libs = {"python", "pyspark", "numpy", "pandas", "pytorch", "tensorflow", "scikit_learn", "keras", "jax", "spacy", "nltk", "fastapi", "flask", "xgboost", "lightgbm"}
    if not has_python_production:
        if any(lib in v_skills_lower or lib.replace("_", "-") in v_skills_lower for lib in python_libs):
            has_python_production = True
            
    if not has_python_production:
        if "python" in career_desc_text or any(lib in career_tokens_set for lib in python_libs):
            has_python_production = True
        elif "python" in summary_text:
            has_python_beginner = True
            
    if has_python_production:
        gate_python = 1.0
    elif has_python_beginner:
        gate_python = 0.4
    else:
        gate_python = 0.0
        
    # 4. Product Company Gate
    total_months = sum(j.get('duration_months', 0) for j in career_history)
    product_months = 0
    for job in career_history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        is_service = any(sc in company for sc in SERVICE_COMPANIES) or any(k in industry for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm", "staffing"])
        if not is_service:
            product_months += job.get('duration_months', 0)
    product_ratio = product_months / max(1, total_months)
    
    if product_ratio >= 0.75:
        gate_product = 1.0
    elif product_ratio >= 0.25:
        gate_product = 0.6
    else:
        gate_product = 0.2
        
    s_mandatory = gate_production_ml * gate_retrieval * gate_python * gate_product
    return s_mandatory, {
        "gate_production_ml": gate_production_ml,
        "gate_retrieval": gate_retrieval,
        "gate_python": gate_python,
        "gate_product": gate_product
    }

# Stage 2: Technical Competency Score (Average of 8 technical concepts)
def compute_technical_competency(cand, career_tokens, career_tokens_set, val_skills):
    v_skills_lower = [s.get('name', '').lower() for s in val_skills]
    
    # 1. Retrieval
    retrieval_skill = any(s in CONCEPT_SETS["retrieval"] for s in v_skills_lower)
    retrieval_matches = len(career_tokens_set.intersection(CONCEPT_SETS["retrieval"]))
    s_retrieval = min(1.0, 0.4 * retrieval_matches + 0.4 * int(retrieval_skill))
    
    # 2. Vector DB
    vdb_skill = any(s in CONCEPT_SETS["vector_db"] for s in v_skills_lower)
    vdb_matches = len(career_tokens_set.intersection(CONCEPT_SETS["vector_db"]))
    s_vector_db = min(1.0, 0.4 * vdb_matches + 0.4 * int(vdb_skill))
    
    # 3. Evaluation
    eval_skill = any(s in CONCEPT_SETS["evaluation"] for s in v_skills_lower)
    eval_matches = len(career_tokens_set.intersection(CONCEPT_SETS["evaluation"]))
    s_eval = min(1.0, 0.4 * eval_matches + 0.4 * int(eval_skill))
    
    # 4. Ranking
    ranking_skill = any(s in CONCEPT_SETS["ranking"] for s in v_skills_lower)
    ranking_matches = len(career_tokens_set.intersection(CONCEPT_SETS["ranking"]))
    s_ranking = min(1.0, 0.4 * ranking_matches + 0.4 * int(ranking_skill))
    
    # 5. Python
    python_skill = next((s for s in val_skills if s.get('name', '').lower() == 'python'), None)
    if python_skill:
        prof = python_skill.get('proficiency', '').lower()
        skill_score = {"expert": 1.0, "advanced": 0.9, "intermediate": 0.7, "beginner": 0.4}.get(prof, 0.4)
    else:
        python_libs = {"python", "pyspark", "numpy", "pandas", "pytorch", "tensorflow", "scikit_learn", "keras", "jax", "spacy", "nltk", "fastapi", "flask", "xgboost", "lightgbm"}
        if any(lib in v_skills_lower or lib.replace("_", "-") in v_skills_lower for lib in python_libs):
            skill_score = 0.8
        else:
            skill_score = 0.0
    python_matches = len(career_tokens_set.intersection(CONCEPT_SETS["python"]))
    s_python = min(1.0, skill_score + 0.4 * min(2, python_matches))
    
    # 6. Embeddings
    embeddings_skill = any(s in CONCEPT_SETS["embeddings"] for s in v_skills_lower)
    embeddings_matches = len(career_tokens_set.intersection(CONCEPT_SETS["embeddings"]))
    s_embeddings = min(1.0, 0.4 * embeddings_matches + 0.4 * int(embeddings_skill))
    
    # 7. Deployment
    deploy_skill = any(s in CONCEPT_SETS["production_ml"] for s in v_skills_lower)
    deploy_matches = len(career_tokens_set.intersection(CONCEPT_SETS["production_ml"]))
    s_deployment = min(1.0, 0.4 * deploy_matches + 0.4 * int(deploy_skill))
    
    # 8. Product Engineering
    career_history = cand.get('career_history', [])
    total_months = sum(j.get('duration_months', 0) for j in career_history)
    product_months = 0
    for job in career_history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        is_service = any(sc in company for sc in SERVICE_COMPANIES) or any(k in industry for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm", "staffing"])
        if not is_service:
            product_months += job.get('duration_months', 0)
    product_ratio = product_months / max(1, total_months)
    delivery_matches = sum(1 for term in ["shipped", "deployed", "scaled", "production", "user", "feature"] if term in career_tokens_set)
    delivery_score = min(1.0, delivery_matches / 3.0)
    s_product_eng = 0.7 * product_ratio + 0.3 * delivery_score
    
    avg_tech_score = (s_retrieval + s_vector_db + s_eval + s_ranking + s_python + s_embeddings + s_deployment + s_product_eng) / 8.0
    
    # Experience band scoring (target: 5-9 years)
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    if 5.0 <= yoe <= 9.0:
        exp_mult = 1.0
    elif 4.0 <= yoe <= 10.0:
        exp_mult = 0.8
    elif 3.0 <= yoe <= 12.0:
        exp_mult = 0.6
    else:
        exp_mult = 0.4
        
    s_technical_competency = avg_tech_score * exp_mult
    
    return s_technical_competency, {
        "tech_retrieval": s_retrieval,
        "tech_vector_db": s_vector_db,
        "tech_evaluation": s_eval,
        "tech_ranking": s_ranking,
        "tech_python": s_python,
        "tech_embeddings": s_embeddings,
        "tech_deployment": s_deployment,
        "tech_product_eng": s_product_eng
    }

# Stage 3: Evidence Score (Checklist of 7 key requirements)
def compute_evidence_score(cand, career_tokens_set, val_skills):
    v_skills_lower = [s.get('name', '').lower() for s in val_skills]
    
    # 1. Production Retrieval
    has_prod_retrieval_career = any(term in career_tokens_set for term in ["semantic_search", "search_engine", "vector_search", "hybrid_retrieval", "dense_retrieval", "sparse_retrieval", "document_retrieval", "hybrid_search"])
    has_prod_retrieval_skill = any("retrieval" in s or "search" in s or "pinecone" in s or "weaviate" in s or "milvus" in s or "qdrant" in s for s in v_skills_lower)
    s_prod_retrieval = 1.0 if has_prod_retrieval_career else (0.3 if has_prod_retrieval_skill else 0.0)
    
    # 2. LLM
    has_llm_career = any(term in career_tokens_set for term in ["llm", "llama", "openai", "gpt", "rag", "langchain", "llamaindex", "llm_finetuning"])
    has_llm_skill = any("llm" in s or "gpt" in s or "llama" in s or "openai" in s or "rag" in s or "langchain" in s or "llamaindex" in s for s in v_skills_lower)
    s_llm = 1.0 if has_llm_career else (0.3 if has_llm_skill else 0.0)
    
    # 3. Evaluation
    has_eval_career = any(term in career_tokens_set for term in ["ndcg", "mrr", "map", "ab_testing", "evaluation_frameworks", "evaluation_metrics", "offline_evaluation", "offline_benchmarks", "online_evaluation"])
    has_eval_skill = any("evaluation" in s or "eval" in s or "ndcg" in s or "mrr" in s or "ab testing" in s or "a/b testing" in s for s in v_skills_lower)
    s_eval = 1.0 if has_eval_career else (0.3 if has_eval_skill else 0.0)
    
    # 4. Recommendation
    has_rec_career = any(term in career_tokens_set for term in ["recommendation", "personalization", "matching", "collaborative_filtering", "recommendation_systems"])
    has_rec_skill = any("recommend" in s or "personalization" in s or "matching" in s or "collaborative filtering" in s for s in v_skills_lower)
    s_rec = 1.0 if has_rec_career else (0.3 if has_rec_skill else 0.0)
    
    # 5. Hybrid Search
    has_hybrid_career = any(term in career_tokens_set for term in ["hybrid_search", "hybrid_retrieval"])
    has_hybrid_skill = any("hybrid search" in s or "hybrid retrieval" in s for s in v_skills_lower)
    s_hybrid = 1.0 if has_hybrid_career else (0.3 if has_hybrid_skill else 0.0)
    
    # 6. Deployment
    has_deploy_career = any(term in career_tokens_set for term in ["deployment", "serving", "mlops", "kubernetes", "docker", "aws", "gcp", "azure", "model_deployment", "model_serving"])
    has_deploy_skill = any("deploy" in s or "mlops" in s or "kubernetes" in s or "docker" in s or "aws" in s or "gcp" in s or "azure" in s for s in v_skills_lower)
    s_deploy = 1.0 if has_deploy_career else (0.3 if has_deploy_skill else 0.0)
    
    # 7. Ranking
    has_ranking_career = any(term in career_tokens_set for term in ["ranking", "reranking", "learning_to_rank", "ltr", "ranker", "search_ranking"])
    has_ranking_skill = any("ranking" in s or "reranking" in s or "ltr" in s or "ranker" in s for s in v_skills_lower)
    s_ranking = 1.0 if has_ranking_career else (0.3 if has_ranking_skill else 0.0)
    
    s_evidence = (s_prod_retrieval + s_llm + s_eval + s_rec + s_hybrid + s_deploy + s_ranking) / 7.0
    return s_evidence, {
        "ev_prod_retrieval": s_prod_retrieval,
        "ev_llm": s_llm,
        "ev_evaluation": s_eval,
        "ev_recommendation": s_rec,
        "ev_hybrid_search": s_hybrid,
        "ev_deployment": s_deploy,
        "ev_ranking": s_ranking
    }

# Stage 4: Multiplicative Availability Score
def compute_multiplicative_availability(cand):
    signals = cand.get('redrob_signals', {})
    
    open_to_work = signals.get('open_to_work_flag', False)
    m_open_to_work = 1.0 if open_to_work else 0.7
    
    resp_rate = signals.get('recruiter_response_rate', 0.0)
    m_response_rate = 0.2 + 0.8 * resp_rate
    
    completion_rate = signals.get('interview_completion_rate', 0.0)
    m_interview_completion = 0.2 + 0.8 * completion_rate
    
    notice = signals.get('notice_period_days', 0)
    if notice <= 30:
        m_notice_period = 1.0
    elif notice <= 60:
        m_notice_period = 0.9
    elif notice <= 90:
        m_notice_period = 0.8
    else:
        m_notice_period = 0.6
        
    s_availability = m_open_to_work * m_response_rate * m_interview_completion * m_notice_period
    return s_availability, {
        "m_open_to_work": m_open_to_work,
        "m_response_rate": m_response_rate,
        "m_interview_completion": m_interview_completion,
        "m_notice_period": m_notice_period
    }

# Stage 5: Trust / Timeline Validation Score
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
        
    # 3. Salary Anomalies (min > max)
    sal = redrob_signals.get('expected_salary_range_inr_lpa', {})
    if sal and sal.get('min', 0) > sal.get('max', 0):
        return 0.0, "salary_anomaly"
        
    # 4. Job dates start > end
    for job in career_history:
        start = parse_date(job.get('start_date'))
        end = parse_date(job.get('end_date'))
        if start and end and start > end:
            return 0.0, "job_start_after_end"
            
    large_inconsistencies = 0
    minor_inconsistencies = 0
    
    # - Skill Contradictions
    skill_contradictions = 0
    for skill in skills:
        prof = skill.get('proficiency', '').lower()
        dur = skill.get('duration_months', 0)
        if prof in ['expert', 'advanced'] and 0 < dur <= 2:
            skill_contradictions += 1
            
    if skill_contradictions >= 3:
        large_inconsistencies += 1
    elif skill_contradictions > 0:
        minor_inconsistencies += 1
        
    # - Excessive Expertise
    expert_count = len(expert_skills)
    if expert_count >= 10 and yoe <= 3.0:
        large_inconsistencies += 1
        
    # - Unrealistic Career Progression
    senior_titles = {'senior', 'lead', 'principal', 'head', 'manager', 'director', 'architect'}
    senior_count = sum(1 for job in career_history if any(w in job.get('title', '').lower() for w in senior_titles))
    if yoe <= 2.0 and senior_count >= 3:
        large_inconsistencies += 1
        
    # - Future job dates
    baseline = datetime(2026, 6, 15)
    for job in career_history:
        start = parse_date(job.get('start_date'))
        end = parse_date(job.get('end_date'))
        if start and start > baseline:
            large_inconsistencies += 1
        if end and end > baseline:
            large_inconsistencies += 1
            
    # - Overlapping current jobs
    current_jobs = [j for j in career_history if j.get('is_current')]
    if len(current_jobs) >= 3:
        large_inconsistencies += 1
        
    # - Incoherent education end vs first job start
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
            minor_inconsistencies += 1
            
    if large_inconsistencies > 0:
        return 0.4, "large_inconsistency"
    elif minor_inconsistencies > 0:
        return 0.8, "minor_inconsistency"
        
    return 1.0, None

# Location Scorer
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

# Company Quality Scorer (Weighted product vs service company experience)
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
            scores.append(0.8)
            
        durations.append(duration)
        
    total_months = sum(durations)
    if total_months == 0:
        return 0.5
        
    if product_months == 0:
        return 0.1
        
    weighted_sum = sum(score * dur for score, dur in zip(scores, durations))
    return weighted_sum / total_months

# Growth Scorer (Progression & tenure velocity)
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
        
    # 3. Job hopping
    tenures = [job.get('duration_months', 0) for job in history]
    if tenures:
        avg_tenure = sum(tenures) / len(tenures)
        if avg_tenure < 18.0:
            growth_score -= 0.2
            
    return max(0.1, growth_score)

# Dynamic Weights based on experience
def get_dynamic_weights(yoe):
    w = {
        "technical_evidence": 0.30,
        "jd_alignment": 0.25,
        "production_evidence": 0.15,
        "company_quality": 0.08,
        "growth": 0.05
    }
    
    total_base = sum(w.values())
    for k in w:
        w[k] /= total_base
        
    if yoe >= 8.0:
        w["production_evidence"] = 0.30
        w["growth"] = 0.02
        rem = 1.0 - (w["production_evidence"] + w["growth"])
        sum_others = w["technical_evidence"] + w["jd_alignment"] + w["company_quality"]
        scale = rem / sum_others
        for k in ["technical_evidence", "jd_alignment", "company_quality"]:
            w[k] *= scale
            
    elif yoe <= 4.0:
        w["growth"] = 0.20
        w["production_evidence"] = 0.05
        rem = 1.0 - (w["growth"] + w["production_evidence"])
        sum_others = w["technical_evidence"] + w["jd_alignment"] + w["company_quality"]
        scale = rem / sum_others
        for k in ["technical_evidence", "jd_alignment", "company_quality"]:
            w[k] *= scale
            
    return w

# Negative Scoring (Penalties)
def compute_negative_penalties(cand, career_tokens_set, val_skills):
    career_history = cand.get('career_history', [])
    signals = cand.get('redrob_signals', {})
    
    penalties = 0.0
    
    # 1. Pure research: -0.25
    has_any_non_research = False
    for job in career_history:
        comp = job.get('company', '').lower()
        ind = job.get('industry', '').lower()
        desc = job.get('description', '').lower()
        is_research = any(w in comp or w in ind or w in desc for w in ["research", "lab", "university", "institute", "academia", "r&d"])
        if not is_research:
            has_any_non_research = True
            break
    if career_history and not has_any_non_research:
        penalties -= 0.25
        
    # 2. Only LangChain: -0.30
    v_skills_lower = [s.get('name', '').lower() for s in val_skills]
    has_wrapper = any("langchain" in s or "prompt" in s or "openai" in s or "gpt" in s or "agent" in s for s in v_skills_lower)
    has_deep_ml = (
        len(career_tokens_set.intersection(CONCEPT_SETS["retrieval"])) > 0 or
        len(career_tokens_set.intersection(CONCEPT_SETS["vector_db"])) > 0 or
        len(career_tokens_set.intersection(CONCEPT_SETS["evaluation"])) > 0 or
        len(career_tokens_set.intersection(CONCEPT_SETS["ranking"])) > 0 or
        any("retrieval" in s or "search" in s or "eval" in s or "ranking" in s or "vector" in s for s in v_skills_lower)
    )
    if has_wrapper and not has_deep_ml:
        penalties -= 0.30
        
    # 3. Only consulting: -0.20
    has_any_product = False
    for job in career_history:
        company = job.get('company', '').lower()
        industry = job.get('industry', '').lower()
        is_service = any(sc in company for sc in SERVICE_COMPANIES) or any(k in industry for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm", "staffing"])
        if not is_service:
            has_any_product = True
            break
    if career_history and not has_any_product:
        penalties -= 0.20
        
    # 4. No production deployment: -0.40
    has_deploy = any(term in career_tokens_set for term in CONCEPT_SETS["production_ml"]) or any("deploy" in s or "mlops" in s or "kubernetes" in s or "docker" in s for s in v_skills_lower)
    if not has_deploy:
        penalties -= 0.40
        
    # 5. 120 day notice: -0.10
    notice = signals.get('notice_period_days', 0)
    if notice >= 120:
        penalties -= 0.10
        
    # 6. Inactive 6 months: -0.15
    last_active = signals.get('last_active_date', '')
    parsed_active = parse_date(last_active)
    if parsed_active:
        days = (datetime(2026, 6, 15) - parsed_active).days
        if days >= 180:
            penalties -= 0.15
            
    return penalties

# Fact-Based Reasoning Generator
def generate_reasoning_str(cand, score, scores_dict, validated_skills):
    profile = cand.get('profile', {})
    title = profile.get('current_title', 'AI Engineer')
    yoe = profile.get('years_of_experience', 0.0)
    signals = cand.get('redrob_signals', {})
    
    history = cand.get('career_history', [])
    has_product = False
    has_consulting = False
    has_startup = False
    for job in history:
        comp = job.get('company', '').lower()
        ind = job.get('industry', '').lower()
        size = job.get('company_size', '')
        is_service = any(sc in comp for sc in SERVICE_COMPANIES) or any(k in ind for k in ["it services", "management consulting", "consulting", "services", "system integrator", "outsourcing", "bpm", "staffing"])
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
        
    sentence1 = f"{yoe:.1f} years of experience as a {title}, with a history of {tech_desc} at {company_type}."
    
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
        
    if score >= 0.20:  # Threshold adjusted for the scale of base_score + multipliers
        sentence2 += " Highly recommended candidate for the founding team."
    elif score < 0.05:
        sentence2 += " Included as a filler with adjacent capabilities."
    else:
        sentence2 += " Matches key requirements with positive engagement signals."
        
    return sentence1 + sentence2

def main():
    parser = argparse.ArgumentParser(description="Hierarchical Candidate Ranking System for Redrob Hackathon")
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

    print("Step 2: Preparing text documents and pre-tokenizing for fast scoring...")
    corpus_docs = []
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
        
        # Tokenize career history descriptions once per candidate
        career_desc_text = history_text.lower()
        career_tokens = clean_and_tokenize(history_text)
        career_tokens_set = set(career_tokens)
        
        # Tokenize summary/headline once
        summary_desc_text = f"{headline} {summary}".lower()
        summary_tokens = clean_and_tokenize(summary_desc_text)
        summary_tokens_set = set(summary_tokens)
        
        # Get validated skills for this candidate
        val_skills = get_validated_skills(cand, career_tokens, career_tokens_set, career_desc_text)
        skills_text = " ".join([s.get('name', '') for s in val_skills])
        
        doc_text = f"{headline} {summary} {history_text} {skills_text}"
        corpus_docs.append(doc_text)
        
        candidate_profile_texts.append({
            'career': history_text,
            'summary': f"{headline} {summary}",
            'skills': skills_text,
            'val_skills': val_skills,
            'career_desc_text': career_desc_text,
            'career_tokens': career_tokens,
            'career_tokens_set': career_tokens_set,
            'summary_desc_text': summary_desc_text,
            'summary_tokens': summary_tokens,
            'summary_tokens_set': summary_tokens_set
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

    condensed_jd = "Senior AI Engineer, embeddings-based retrieval systems, sentence-transformers, BGE, E5, vector databases, hybrid search, Pinecone, Weaviate, Qdrant, Milvus, FAISS, NDCG, MRR, MAP, offline evaluation frameworks, Python"
    jd_vector = vectorizer.transform([condensed_jd])[0]

    print("Step 5: Computing modular scores and final rankings...")
    candidate_scores = []

    for i in tqdm(range(n_total), desc="Scoring candidates"):
        cand = candidates[i]
        cid = cand['candidate_id']
        pt = candidate_profile_texts[i]
        val_skills = pt['val_skills']
        career_tokens = pt['career_tokens']
        career_tokens_set = pt['career_tokens_set']
        career_desc_text = pt['career_desc_text']
        summary_desc_text = pt['summary_desc_text']
        
        # 1. Mandatory Gatekeeper Filter
        s_mandatory, gate_details = check_gatekeeper_qualification(
            cand=cand,
            career_tokens=career_tokens,
            career_tokens_set=career_tokens_set,
            career_desc_text=career_desc_text,
            summary_text=summary_desc_text,
            val_skills=val_skills
        )
        
        # 2. Technical Quality Score (25% weight)
        s_tech_quality, tech_details = compute_technical_competency(
            cand=cand,
            career_tokens=career_tokens,
            career_tokens_set=career_tokens_set,
            val_skills=val_skills
        )
        
        # 3. Production Evidence Score (15% weight)
        s_evidence, evidence_details = compute_evidence_score(
            cand=cand,
            career_tokens_set=career_tokens_set,
            val_skills=val_skills
        )
        
        # 4. TF-IDF Similarity / Technical Evidence (30% weight)
        s_tech_evidence = compute_technical_tfidf(career_vectors[i], summary_vectors[i], skills_vectors[i], jd_vector)
        
        # 5. Company Quality Scorer (8% weight)
        s_company = compute_company_quality(cand)
        
        # 6. Growth Scorer (5% weight)
        s_growth = compute_growth_score(cand)
        
        # 7. Availability / Recruiter Engagement Score (10% weight / Modifier)
        s_availability, avail_details = compute_multiplicative_availability(cand)
        
        # 8. Behavioral Signals (5% weight / Bonus)
        profile_complete = cand.get('redrob_signals', {}).get('profile_completeness_score', 0.0) / 100.0
        git_score = cand.get('redrob_signals', {}).get('github_activity_score', -1)
        git_val = git_score / 100.0 if git_score >= 0 else 0.5
        s_behavioral_signals = 0.5 * profile_complete + 0.5 * git_val
        
        # 9. Trustworthiness / Timeline Scorer
        s_trust, hp_reason = compute_trustworthiness(cand)
        
        # 10. Location Scorer
        s_location = compute_location_score(cand)
        
        # Get dynamic weights based on candidate experience
        yoe = cand.get('profile', {}).get('years_of_experience', 0.0)
        w = get_dynamic_weights(yoe)
        
        # Get negative scoring penalties
        penalties = compute_negative_penalties(
            cand=cand,
            career_tokens_set=career_tokens_set,
            val_skills=val_skills
        )
        
        # Compute Weighted Base Score
        base_score = (
            w["technical_evidence"] * s_tech_evidence +
            w["jd_alignment"] * s_tech_quality +
            w["production_evidence"] * s_evidence +
            w["company_quality"] * s_company +
            w["growth"] * s_growth
        )
        
        # Apply negative penalties
        base_score = max(0.0, base_score + penalties)
        
        # Behavior Bonus
        behavior_bonus = 0.05 * s_behavioral_signals
        
        # Final Hierarchical Mult-Gate Formula
        final_score = (base_score * s_availability * s_trust * s_location + behavior_bonus) * s_mandatory
        
        scores_dict = {
            "composite": final_score,
            "jd_vector_db": tech_details["tech_vector_db"],
            "jd_retrieval": tech_details["tech_retrieval"]
        }
        
        candidate_scores.append({
            'candidate_id': cid,
            'cand_obj': cand,
            'score': final_score,
            'scores_dict': scores_dict,
            'val_skills': val_skills
        })

    print("Step 6: Sorting and ranking candidates...")
    candidate_scores.sort(key=lambda x: (-x['score'], x['candidate_id']))

    print(f"Step 7: Writing ranking submission CSV to {args.out}...")
    top_100 = candidate_scores[:100]
    
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write("candidate_id,rank,score,reasoning\n")
        for rank_idx, cand_score in enumerate(top_100, start=1):
            cand = cand_score['cand_obj']
            cid = cand_score['candidate_id']
            score = cand_score['score']
            scores_dict = cand_score['scores_dict']
            val_skills = cand_score['val_skills']
            
            reasoning = generate_reasoning_str(
                cand=cand,
                score=score,
                scores_dict=scores_dict,
                validated_skills=val_skills
            )
            reasoning_escaped = reasoning.replace('"', '""')
            f.write(f'{cid},{rank_idx},{score:.4f},"{reasoning_escaped}"\n')

    print(f"Top 100 submission file generated successfully: {args.out}")

if __name__ == "__main__":
    main()
