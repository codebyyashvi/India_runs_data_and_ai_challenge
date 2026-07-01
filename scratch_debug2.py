import json
candidates = []
with open("sample_candidates.jsonl", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            candidates.append(json.loads(line))

cand_31 = next(c for c in candidates if c["candidate_id"] == "CAND_0000031")
print("Headline:", cand_31["profile"].get("headline"))
print("Summary:", cand_31["profile"].get("summary"))
print("Skills:")
for s in cand_31.get("skills", []):
    print(f" - {s}")
print("Career History:")
for job in cand_31.get("career_history", []):
    print(f"Company: {job.get('company')}, Title: {job.get('title')}")
    print(f"Description: {job.get('description')}")
