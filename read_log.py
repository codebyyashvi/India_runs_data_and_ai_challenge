with open(r"C:\Users\yashv\.gemini\antigravity-ide\brain\82a19a73-de5c-4da5-ba10-b40264da7977\.system_generated\tasks\task-121.log", "r", encoding="utf-8") as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")
print("--- Last 10 lines ---")
for line in lines[-10:]:
    # Split by \r to get the last progress update of tqdm
    sublines = line.split('\r')
    print("Line:")
    for sl in sublines[-3:]:
        print("  ", sl.strip()[:150])
