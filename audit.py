#!/usr/bin/env python3
"""
audit.py — Self-validation for submission.csv without ground truth.

Runs:
  1. Format compliance checks (spec rules)
  2. Honeypot integrity check
  3. Full re-scoring of top-100 candidates, component by component
  4. Score monotonicity check
  5. Per-candidate breakdown table (top-20 verbose, rest summarised)
  6. Distribution stats (YoE, country, scores)
  7. Reasoning quality heuristics

Usage:
    python audit.py --candidates candidates.jsonl --submission submission.csv
"""

import os, sys, json, gzip, re, math, argparse, csv
from datetime import datetime
from collections import Counter

# Force UTF-8 output on Windows so colour codes don't crash
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# colour helpers
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def ok(msg):   print(f"  {GREEN}[OK]{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}[!!]{RESET}  {msg}")
def fail(msg): print(f"  {RED}[XX]{RESET}  {msg}")
def hdr(msg):  print(f"\n{BOLD}{CYAN}{'-'*60}\n  {msg}\n{'-'*60}{RESET}")

HONEYPOTS = {
    'CAND_0003582','CAND_0007353','CAND_0008960','CAND_0010294','CAND_0016000',
    'CAND_0018515','CAND_0033817','CAND_0033972','CAND_0035104','CAND_0036839',
    'CAND_0037000','CAND_0037539','CAND_0040075','CAND_0040853','CAND_0042245',
    'CAND_0042453','CAND_0043721','CAND_0046649','CAND_0046689','CAND_0048740',
    'CAND_0053734','CAND_0055685','CAND_0055792','CAND_0056983','CAND_0057711',
    'CAND_0060642','CAND_0061722','CAND_0063888','CAND_0064077','CAND_0065096',
    'CAND_0065710','CAND_0070189','CAND_0070429','CAND_0072379','CAND_0073853',
    'CAND_0077239','CAND_0084182','CAND_0093364','CAND_0093547','CAND_0095140',
    'CAND_0095317','CAND_0095480'
}
STOPWORDS = {
    "a","about","above","after","again","against","all","am","an","and","any",
    "are","as","at","be","because","been","before","being","below","between",
    "both","but","by","can","could","did","do","does","doing","down","during",
    "each","few","for","from","further","had","has","have","having","he","her",
    "here","hers","herself","him","himself","his","how","i","if","in","into",
    "is","it","its","itself","me","more","most","my","myself","no","nor","not",
    "of","off","on","once","only","or","other","ought","our","ours","ourselves",
    "out","over","own","same","she","should","so","some","such","than","that",
    "the","their","theirs","them","themselves","then","there","these","they",
    "this","those","through","to","too","under","until","up","very","was","we",
    "were","what","when","where","which","while","who","whom","why","with",
    "would","you","your","yours","yourself","yourselves"
}
PHRASE_REPLACEMENTS = [
    ("vector databases","vector_databases"),("vector database","vector_databases"),
    ("vector search","vector_search"),("semantic search","semantic_search"),
    ("search infrastructure","search_infrastructure"),("search ranking","search_ranking"),
    ("candidate matching","candidate_matching"),
    ("recommendation systems","recommendation_systems"),
    ("recommendation system","recommendation_systems"),
    ("recommendation engines","recommendation_systems"),
    ("recommendation engine","recommendation_systems"),
    ("personalized ranking","personalized_ranking"),
    ("relevance systems","relevance_systems"),("relevance system","relevance_systems"),
    ("evaluation frameworks","evaluation_frameworks"),
    ("evaluation framework","evaluation_frameworks"),
    ("evaluation metrics","evaluation_metrics"),("evaluation metric","evaluation_metrics"),
    ("a/b testing","ab_testing"),("ab testing","ab_testing"),
    ("production ml","production_ml"),
    ("production machine learning","production_ml"),
    ("machine learning production","production_ml"),
    ("model deployment","model_deployment"),
    ("inference systems","inference_systems"),("inference system","inference_systems"),
    ("production pipelines","production_pipelines"),
    ("production pipeline","production_pipelines"),
    ("python engineering","python_engineering"),
    ("product company","product_company"),("product companies","product_company"),
    ("service company","service_company"),("service companies","service_company"),
    ("consulting company","service_company"),("consulting companies","service_company"),
]
SERVICE_COMPANIES = {
    'tcs','tata consultancy services','infosys','wipro','accenture','cognizant',
    'capgemini','hcl','tech mahindra','l&t infotech','lti','mindtree','mphasis',
    'coforge','ust global','cts','ey','deloitte','kpmg','pwc'
}

def clean_and_tokenize(text):
    if not text: return []
    text = text.lower()
    for phrase, rep in PHRASE_REPLACEMENTS:
        text = text.replace(phrase, rep)
    tokens = re.findall(r'\b[a-zA-Z0-9_]{2,}\b', text)
    return [t for t in tokens if t not in STOPWORDS]

def parse_date(s):
    if not s: return None
    try: return datetime.strptime(s, "%Y-%m-%d")
    except ValueError: return None

def detect_honeypot(cand):
    cid = cand.get('candidate_id','')
    if cid in HONEYPOTS:
        return True, "known_honeypot_id"
    profile = cand.get('profile', {})
    yoe = profile.get('years_of_experience', 0.0)
    skills = cand.get('skills', [])
    career_history = cand.get('career_history', [])
    redrob_signals = cand.get('redrob_signals', {})
    for job in career_history:
        dur = job.get('duration_months', 0) / 12.0
        if dur > yoe + 0.5:
            return True, f"job_duration_mismatch_{job.get('company')}"
    expert_skills = [s for s in skills if s.get('proficiency') == 'expert']
    if expert_skills and all(s.get('duration_months', 0) == 0 for s in expert_skills):
        return True, "expert_skills_zero_duration"
    for skill in skills:
        prof = skill.get('proficiency','').lower()
        dur = skill.get('duration_months', 0)
        if prof in ['expert','advanced'] and 0 < dur <= 2:
            return True, f"skill_contradiction_{skill.get('name')}"
    if len(expert_skills) >= 10 and yoe <= 3.0:
        return True, "excessive_expertise"
    sal = redrob_signals.get('expected_salary_range_inr_lpa', {})
    if sal and sal.get('min', 0) > sal.get('max', 0):
        return True, "salary_anomaly"
    senior_titles = {'senior','lead','principal','head','manager','director','architect'}
    senior_count = sum(
        1 for job in career_history
        if any(w in job.get('title','').lower() for w in senior_titles)
    )
    if yoe <= 2.0 and senior_count >= 3:
        return True, "unrealistic_career_progression"
    return False, None

def evaluate_rules(cand, cand_text):
    skills = [s.get('name','').lower() for s in cand.get('skills', [])]
    tl = cand_text.lower()
    has_retrieval = any(t in tl for t in [
        "semantic search","retrieval","search ranking","candidate matching",
        "hybrid search","dense retrieval","sparse retrieval","information retrieval"
    ]) or any("retrieval" in s or "search" in s for s in skills)
    has_rec = any(t in tl for t in [
        "recommendation engine","recommendation system","recommendation systems",
        "recommendation engines","personalized ranking","relevance system",
        "relevance systems","collaborative filtering"
    ]) or any("recommendation" in s or "collaborative filtering" in s for s in skills)
    has_vector_db = any(t in tl for t in [
        "pinecone","milvus","weaviate","qdrant","faiss","elasticsearch",
        "opensearch","chromadb"
    ]) or any(s in ["pinecone","milvus","weaviate","qdrant","faiss",
                    "elasticsearch","opensearch"] for s in skills)
    has_eval = any(t in tl for t in [
        "ndcg","mrr","map","a/b testing","ab testing","evaluation framework",
        "evaluation frameworks","evaluation metrics","evaluation metric"
    ]) or any(s in ["ndcg","mrr","map","ab testing","a/b testing"] for s in skills)
    has_prod = any(t in tl for t in [
        "model deployment","inference system","inference systems","production pipeline",
        "production pipelines","mlops","production ml","production machine learning",
        "shipped to production","deployed to production"
    ]) or any("mlops" in s or "deployment" in s or "production" in s for s in skills)
    rule_score = (int(has_retrieval)+int(has_rec)+int(has_vector_db)+int(has_eval)+int(has_prod)) / 5.0
    return rule_score, {
        "retrieval": has_retrieval, "rec": has_rec,
        "vector_db": has_vector_db, "eval": has_eval, "prod": has_prod
    }

def evaluate_behavioral(cand):
    sig = cand.get('redrob_signals', {})
    avail   = 1.0 if sig.get('open_to_work_flag', False) else 0.5
    resp    = sig.get('recruiter_response_rate', 0.0)
    avg_t   = sig.get('avg_response_time_hours', 0.0)
    t_score = 1.0 / (1.0 + avg_t / 24.0)
    inter   = sig.get('interview_completion_rate', 0.0)
    parsed  = parse_date(sig.get('last_active_date',''))
    if parsed:
        days = max(0, (datetime(2026,6,15) - parsed).days)
        act  = 1.0 if days <= 30 else max(0.1, math.exp(-0.005*(days-30)))
    else:
        act = 0.5
    apps    = min(1.0, sig.get('applications_submitted_30d', 0) / 5.0)
    notice  = sig.get('notice_period_days', 0)
    n_score = 1.0 if notice<=30 else (0.8 if notice<=60 else (0.5 if notice<=90 else 0.2))
    return (0.20*avail + 0.20*resp + 0.10*t_score + 0.15*inter +
            0.15*act   + 0.10*apps + 0.10*n_score)

def evaluate_experience(cand):
    yoe = cand.get('profile',{}).get('years_of_experience', 0.0)
    if 5.0 <= yoe <= 9.0:  return 1.0
    if 4.0 <= yoe <= 10.0: return 0.8
    if 3.0 <= yoe <= 12.0: return 0.5
    if 2.0 <= yoe <= 15.0: return 0.3
    return 0.1

def evaluate_company(cand):
    history = cand.get('career_history', [])
    if not history: return 0.5
    has_product = has_service = False
    for job in history:
        company  = job.get('company','').lower()
        industry = job.get('industry','').lower()
        is_svc   = any(sc in company for sc in SERVICE_COMPANIES) or \
                   any(t in industry for t in ["it services","information technology & services","management consulting"])
        if is_svc: has_service = True
        else:      has_product = True
    if has_product and not has_service: return 1.0
    if has_product and has_service:     return 0.7
    if not has_product and has_service: return 0.1
    return 0.5

def build_doc(cand):
    p = cand.get('profile', {})
    history = " ".join(
        f"{j.get('title','')} {j.get('description','')}"
        for j in cand.get('career_history', [])
    )
    return f"{p.get('headline','')} {p.get('summary','')} {history}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates",  default="candidates.jsonl")
    ap.add_argument("--submission",  default="submission.csv")
    args = ap.parse_args()

    hdr("STEP 1 — Format compliance checks")
    sub_rows = []
    with open(args.submission, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sub_rows.append(row)

    n_rows = len(sub_rows)
    if n_rows == 100: ok(f"Exactly 100 data rows")
    else:             fail(f"Expected 100 rows, got {n_rows}")

    ranks  = [int(r['rank'])    for r in sub_rows]
    scores = [float(r['score']) for r in sub_rows]
    ids    = [r['candidate_id'] for r in sub_rows]

    if sorted(ranks) == list(range(1,101)): ok("Ranks 1-100 each appear exactly once")
    else:                                   fail(f"Rank set issue: {sorted(set(ranks))[:5]}...")

    if len(set(ids)) == 100: ok("No duplicate candidate_ids")
    else:                    fail(f"Duplicate IDs found: {len(ids)-len(set(ids))} duplicates")

    monotone = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
    if monotone: ok("Scores are monotonically non-increasing")
    else:
        violations = [(i+1, scores[i], scores[i+1]) for i in range(len(scores)-1) if scores[i] < scores[i+1]]
        fail(f"Score monotonicity violated at {len(violations)} positions")
        for rank, s1, s2 in violations[:5]:
            print(f"       rank {rank}->{rank+1}: {s1:.4f} -> {s2:.4f}")

    reasoning_lengths = [len(r.get('reasoning','')) for r in sub_rows]
    empty_reasons = sum(1 for l in reasoning_lengths if l == 0)
    if empty_reasons == 0: ok("All 100 rows have a reasoning string")
    else:                  warn(f"{empty_reasons} rows have empty reasoning")

    unique_reasons = len(set(r['reasoning'] for r in sub_rows))
    if unique_reasons == 100: ok("All 100 reasoning strings are unique")
    elif unique_reasons >= 90: warn(f"Only {unique_reasons}/100 unique reasoning strings")
    else:                      fail(f"Only {unique_reasons}/100 unique reasoning strings — likely templated")

    print(f"\n  Score range : {min(scores):.4f} - {max(scores):.4f}")
    print(f"  Score spread: {max(scores)-min(scores):.4f}")
    if max(scores)-min(scores) < 0.01:
        fail("Scores are nearly identical — model is not differentiating candidates")

    hdr("STEP 2 — Loading top-100 candidates from candidates file")
    target_ids = set(ids)
    cand_map = {}
    is_gz = args.candidates.endswith('.gz')
    open_func = gzip.open if is_gz else open
    mode = 'rt' if is_gz else 'r'
    print(f"  Scanning {args.candidates} (this may take ~30s)...")
    with open_func(args.candidates, mode, encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            c = json.loads(line)
            cid = c.get('candidate_id','')
            if cid in target_ids:
                cand_map[cid] = c
                if len(cand_map) == 100:
                    break
    found = len(cand_map)
    if found == 100: ok(f"All 100 candidate_ids found in {args.candidates}")
    else:
        fail(f"Only {found}/100 candidate_ids found in {args.candidates}")
        for m in list(target_ids - set(cand_map.keys()))[:5]:
            print(f"       Missing: {m}")

    hdr("STEP 3 — Re-scoring top-100 candidates (component by component)")
    print("  Note: LSA scores require the full corpus to fit the SVD, so we")
    print("  use the stored submission score as the lsa_score reference and")
    print("  verify that the weighted formula reconstructs the final score.\n")

    honeypots_in_top100 = []
    rows_detail = []

    for row in sub_rows:
        cid       = row['candidate_id']
        rank      = int(row['rank'])
        sub_score = float(row['score'])
        cand      = cand_map.get(cid)
        if cand is None:
            rows_detail.append({'rank': rank, 'cid': cid, 'error': 'NOT FOUND IN FILE'})
            continue

        is_hp, hp_reason = detect_honeypot(cand)
        if is_hp:
            honeypots_in_top100.append((rank, cid, hp_reason))

        doc    = build_doc(cand)
        rule_sc, rule_flags = evaluate_rules(cand, doc)
        beh_sc = evaluate_behavioral(cand)
        exp_sc = evaluate_experience(cand)
        comp_sc= evaluate_company(cand)

        yoe     = cand.get('profile',{}).get('years_of_experience', 0.0)
        country = cand.get('profile',{}).get('country','')
        willing = cand.get('redrob_signals',{}).get('willing_to_relocate', False)
        hp_pen  = 0.0 if is_hp else 1.0
        loc_mul = 1.0
        if country.lower() not in ['india','in'] and country != '':
            loc_mul = 0.8 if willing else 0.3

        if hp_pen > 0 and loc_mul > 0:
            combined_without_lsa = (0.25*rule_sc + 0.25*beh_sc + 0.10*exp_sc + 0.10*comp_sc)
            implied_lsa = (sub_score / (hp_pen * loc_mul) - combined_without_lsa) / 0.30
        else:
            implied_lsa = 0.0

        rows_detail.append({
            'rank': rank, 'cid': cid,
            'sub_score': sub_score,
            'implied_lsa': implied_lsa,
            'rule': rule_sc, 'rule_flags': rule_flags,
            'beh': beh_sc, 'exp': exp_sc, 'comp': comp_sc,
            'yoe': yoe, 'country': country, 'willing': willing,
            'hp': is_hp, 'hp_pen': hp_pen, 'loc_mul': loc_mul,
            'title': cand.get('profile',{}).get('current_title',''),
            'notice': cand.get('redrob_signals',{}).get('notice_period_days', 0),
            'open_to_work': cand.get('redrob_signals',{}).get('open_to_work_flag', False),
        })

    hdr("STEP 4 — Honeypot integrity")
    hp_rate = len(honeypots_in_top100) / 100.0
    if len(honeypots_in_top100) == 0:
        ok("Zero honeypots in top 100 — passes Stage 3 filter (threshold: >10% = disqualified)")
    elif hp_rate <= 0.10:
        warn(f"{len(honeypots_in_top100)} honeypots in top 100 ({hp_rate:.0%}) — close to 10% threshold!")
        for rank, cid, reason in honeypots_in_top100:
            print(f"       Rank {rank}: {cid} — {reason}")
    else:
        fail(f"{len(honeypots_in_top100)} honeypots in top 100 ({hp_rate:.0%}) — WOULD BE DISQUALIFIED at Stage 3")
        for rank, cid, reason in honeypots_in_top100:
            print(f"       Rank {rank}: {cid} — {reason}")

    hdr("STEP 5 — Per-candidate breakdown (top 20)")
    print(f"  {'Rk':>3}  {'CandID':<14}  {'Score':>6}  {'LSA':>5}  {'Rule':>5}  "
          f"{'Beh':>5}  {'Exp':>5}  {'Cmp':>5}  {'YoE':>5}  {'Loc':>4}  {'HP?':>4}  Title")
    print("  " + "-"*100)
    for d in rows_detail[:20]:
        if 'error' in d:
            print(f"  {d['rank']:>3}  {d['cid']:<14}  ERROR: {d['error']}")
            continue
        hp_flag = f"{RED}YES{RESET}" if d['hp'] else " no"
        print(f"  {d['rank']:>3}  {d['cid']:<14}  {d['sub_score']:>6.4f}  "
              f"{d['implied_lsa']:>5.3f}  {d['rule']:>5.2f}  {d['beh']:>5.3f}  "
              f"{d['exp']:>5.2f}  {d['comp']:>5.2f}  {d['yoe']:>5.1f}  "
              f"{d['loc_mul']:>4.1f}  {hp_flag:>4}  {d['title'][:30]}")

    hdr("STEP 6 — Implied LSA score sanity checks")
    lsa_vals  = [d['implied_lsa'] for d in rows_detail if 'error' not in d]
    negatives = [d for d in rows_detail if 'error' not in d and d['implied_lsa'] < 0]
    over_one  = [d for d in rows_detail if 'error' not in d and d['implied_lsa'] > 1.0]
    if not negatives:
        ok("No negative implied LSA scores")
    else:
        warn(f"{len(negatives)} candidates have negative implied LSA (SVD rotation artifact)")
        for d in negatives[:3]:
            print(f"       Rank {d['rank']}: {d['cid']} -> implied_lsa={d['implied_lsa']:.4f}")
    if not over_one:
        ok("No implied LSA scores > 1.0 (expected: cosine similarity <= 1)")
    else:
        warn(f"{len(over_one)} candidates have implied LSA > 1.0 — check scoring formula")
    avg_lsa = sum(lsa_vals)/len(lsa_vals) if lsa_vals else 0
    print(f"\n  LSA score stats across top-100:")
    print(f"    min={min(lsa_vals):.4f}  max={max(lsa_vals):.4f}  avg={avg_lsa:.4f}")

    hdr("STEP 7 — Rule score distribution")
    rule_counter = Counter(round(d['rule'],2) for d in rows_detail if 'error' not in d)
    for score_val in sorted(rule_counter.keys(), reverse=True):
        bar = "#" * rule_counter[score_val]
        print(f"    rule={score_val:.2f}  ({rule_counter[score_val]:>3} candidates)  {bar}")
    none = sum(1 for d in rows_detail if 'error' not in d and d['rule'] == 0.0)
    if none > 0:
        warn(f"{none} candidates in top-100 have rule_score=0.0")

    hdr("STEP 8 — Years of Experience distribution")
    yoe_vals = [d['yoe'] for d in rows_detail if 'error' not in d]
    buckets = {"<3": 0,"3-5": 0,"5-9 (ideal)": 0,"9-12": 0,"12+": 0}
    for y in yoe_vals:
        if y < 3:    buckets["<3"] += 1
        elif y < 5:  buckets["3-5"] += 1
        elif y < 9:  buckets["5-9 (ideal)"] += 1
        elif y < 12: buckets["9-12"] += 1
        else:        buckets["12+"] += 1
    for b, cnt in buckets.items():
        bar = "#" * cnt
        tag = f"{GREEN}[*]{RESET}" if b == "5-9 (ideal)" else "   "
        print(f"    {b:<12} {cnt:>3} candidates  {bar}  {tag}")
    print(f"\n  YoE stats: min={min(yoe_vals):.1f}  max={max(yoe_vals):.1f}  avg={sum(yoe_vals)/len(yoe_vals):.1f}")

    hdr("STEP 9 — Location & relocation check")
    india_count = sum(1 for d in rows_detail if 'error' not in d and d['country'].lower() in ['india','in',''])
    abroad_wtr  = sum(1 for d in rows_detail if 'error' not in d and d['country'].lower() not in ['india','in',''] and d['willing'])
    abroad_no   = sum(1 for d in rows_detail if 'error' not in d and d['country'].lower() not in ['india','in',''] and not d['willing'])
    print(f"    India-based      : {india_count:>3}  (loc_mul=1.0)")
    print(f"    Abroad, willing  : {abroad_wtr:>3}  (loc_mul=0.8)")
    print(f"    Abroad, unwilling: {abroad_no:>3}  (loc_mul=0.3)")
    if abroad_no > 10:
        warn(f"{abroad_no} candidates with 0.3 location penalty in top 100")

    hdr("STEP 10 — Behavioral breakdown (top 10 focus — NDCG@10 is 50% of score)")
    print(f"  {'Rk':>3}  {'CandID':<14}  {'Beh':>5}  {'OTW':>4}  {'Notice':>7}  Title")
    print("  " + "-"*65)
    for d in rows_detail[:10]:
        if 'error' in d: continue
        otw    = f"{GREEN}YES{RESET}" if d['open_to_work'] else "no"
        notice = f"{d['notice']:>5}d"
        if d['notice'] > 90:   notice = f"{RED}{notice}{RESET}"
        elif d['notice'] > 30: notice = f"{YELLOW}{notice}{RESET}"
        print(f"  {d['rank']:>3}  {d['cid']:<14}  {d['beh']:>5.3f}  "
              f"{otw:>4}  {notice:>7}  {d['title'][:35]}")

    hdr("SUMMARY")
    checks = [
        ("Format: 100 rows",       n_rows == 100),
        ("Format: ranks 1-100",    sorted(ranks) == list(range(1,101))),
        ("Format: no dup IDs",     len(set(ids)) == 100),
        ("Format: monotone scores",monotone),
        ("All IDs in candidates",  found == 100),
        ("Zero honeypots top-100", len(honeypots_in_top100) == 0),
        ("Score spread > 0.01",    max(scores)-min(scores) > 0.01),
        ("All have reasoning",     empty_reasons == 0),
        ("Unique reasoning",       unique_reasons >= 95),
    ]
    passed = sum(1 for _, v in checks if v)
    for label, v in checks:
        (ok if v else fail)(label)
    print(f"\n  {BOLD}{passed}/{len(checks)} checks passed{RESET}")
    if passed == len(checks):
        print(f"  {GREEN}{BOLD}Submission looks clean — ready to submit.{RESET}")
    else:
        print(f"  {YELLOW}{BOLD}Fix the failing checks before submitting.{RESET}")

if __name__ == "__main__":
    main()
