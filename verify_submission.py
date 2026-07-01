import csv
import sys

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

print("Running validation on submission.csv...")

try:
    with open("submission.csv", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        
        # Check header
        expected_header = ["candidate_id", "rank", "score", "reasoning"]
        if header != expected_header:
            print(f"Error: Header is {header}, expected {expected_header}")
            sys.exit(1)
            
        rows = list(reader)
        print(f"Total candidate rows: {len(rows)}")
        if len(rows) != 100:
            print(f"Error: Submission should contain exactly 100 rows, found {len(rows)}")
            sys.exit(1)
            
        prev_score = float('inf')
        candidate_ids = set()
        honeypots_found = 0
        
        for idx, row in enumerate(rows, start=1):
            if len(row) != 4:
                print(f"Error at row {idx}: length is {len(row)}, expected 4 fields")
                sys.exit(1)
                
            cid, rank_str, score_str, reasoning = row
            
            # Check rank
            if int(rank_str) != idx:
                print(f"Error at row {idx}: rank is {rank_str}, expected {idx}")
                sys.exit(1)
                
            # Check score
            score = float(score_str)
            if score > prev_score:
                print(f"Error at row {idx}: Score {score} is greater than previous score {prev_score}")
                sys.exit(1)
            prev_score = score
            
            # Check unique candidates
            if cid in candidate_ids:
                print(f"Error at row {idx}: Candidate ID {cid} is duplicated")
                sys.exit(1)
            candidate_ids.add(cid)
            
            # Check honeypots
            if cid in HONEYPOTS:
                print(f"Error at row {idx}: Honeypot {cid} found in submission!")
                honeypots_found += 1
                
            # Check reasoning
            if not reasoning.strip():
                print(f"Error at row {idx}: Reasoning string is empty!")
                sys.exit(1)
                
            # Print a few samples of reasoning
            if idx <= 5:
                print(f"Top {idx}: {cid} (Score: {score_str})")
                print(f"  Reasoning: {reasoning}")
                
        if honeypots_found > 0:
            print(f"Error: Found {honeypots_found} honeypots in submission.")
            sys.exit(1)
            
        print("Success: submission.csv is fully valid!")

except Exception as e:
    print(f"An exception occurred during verification: {e}")
    sys.exit(1)
