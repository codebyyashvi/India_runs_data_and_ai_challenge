import json
import rank
import collections

# Load candidates from sample_candidates.jsonl
candidates = []
with open("sample_candidates.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            candidates.append(json.loads(line))

# Let's find CAND_0000031 and CAND_0000005
cand_31 = next(c for c in candidates if c["candidate_id"] == "CAND_0000031")
cand_5 = next(c for c in candidates if c["candidate_id"] == "CAND_0000005")

# Run scoring steps for both candidates
def print_score_breakdown(cand):
    cid = cand["candidate_id"]
    profile = cand.get('profile', {})
    headline = profile.get('headline', '')
    summary = profile.get('summary', '')
    history_desc_list = []
    for job in cand.get('career_history', []):
        title = job.get('title', '')
        desc = job.get('description', '')
        history_desc_list.append(f"{title}: {desc}")
    history_text = " ".join(history_desc_list)
    
    career_desc_text = history_text.lower()
    career_tokens = rank.clean_and_tokenize(history_text)
    career_tokens_set = set(career_tokens)
    
    summary_desc_text = f"{headline} {summary}".lower()
    summary_tokens = rank.clean_and_tokenize(summary_desc_text)
    summary_tokens_set = set(summary_tokens)
    
    val_skills = rank.get_validated_skills(cand, career_tokens, career_tokens_set, career_desc_text)
    
    s_mandatory, gate_details = rank.check_gatekeeper_qualification(
        cand=cand,
        career_tokens=career_tokens,
        career_tokens_set=career_tokens_set,
        career_desc_text=career_desc_text,
        summary_text=summary_desc_text,
        val_skills=val_skills
    )
    
    s_tech_quality, tech_details = rank.compute_technical_competency(
        cand=cand,
        career_tokens=career_tokens,
        career_tokens_set=career_tokens_set,
        val_skills=val_skills
    )
    
    s_evidence, evidence_details = rank.compute_evidence_score(
        cand=cand,
        career_tokens_set=career_tokens_set,
        val_skills=val_skills
    )
    
    s_company = rank.compute_company_quality(cand)
    s_growth = rank.compute_growth_score(cand)
    s_availability, avail_details = rank.compute_multiplicative_availability(cand)
    
    profile_complete = cand.get('redrob_signals', {}).get('profile_completeness_score', 0.0) / 100.0
    git_score = cand.get('redrob_signals', {}).get('github_activity_score', -1)
    git_val = git_score / 100.0 if git_score >= 0 else 0.5
    s_behavioral_signals = 0.5 * profile_complete + 0.5 * git_val
    
    s_trust, hp_reason = rank.compute_trustworthiness(cand)
    s_location = rank.compute_location_score(cand)
    
    yoe = profile.get('years_of_experience', 0.0)
    w = rank.get_dynamic_weights(yoe)
    
    penalties = rank.compute_negative_penalties(
        cand=cand,
        career_tokens_set=career_tokens_set,
        val_skills=val_skills
    )
    
    # We will use dummy TF-IDF tech evidence as 0.2 for debugging
    s_tech_evidence = 0.2
    
    base_score = (
        w["technical_evidence"] * s_tech_evidence +
        w["jd_alignment"] * s_tech_quality +
        w["production_evidence"] * s_evidence +
        w["company_quality"] * s_company +
        w["growth"] * s_growth
    )
    
    base_score_after_penalties = max(0.0, base_score + penalties)
    behavior_bonus = 0.05 * s_behavioral_signals
    final_score = (base_score_after_penalties * s_availability * s_trust * s_location + behavior_bonus) * s_mandatory
    
    print(f"=== Candidate: {cid} ({profile.get('current_title')}) ===")
    print(f"YoE: {yoe}")
    print(f"Mandatory gate score: {s_mandatory} (details: {gate_details})")
    print(f"Technical quality score: {s_tech_quality} (details: {tech_details})")
    print(f"Evidence score: {s_evidence} (details: {evidence_details})")
    print(f"Company quality score: {s_company}")
    print(f"Growth score: {s_growth}")
    print(f"Availability score: {s_availability} (details: {avail_details})")
    print(f"Trust score: {s_trust} (reason: {hp_reason})")
    print(f"Location score: {s_location}")
    print(f"Dynamic weights: {w}")
    print(f"Penalties: {penalties}")
    print(f"Base score: {base_score}")
    print(f"Base score after penalties: {base_score_after_penalties}")
    print(f"Behavior bonus: {behavior_bonus}")
    print(f"Final score: {final_score}")
    print()

print_score_breakdown(cand_31)
print_score_breakdown(cand_5)
