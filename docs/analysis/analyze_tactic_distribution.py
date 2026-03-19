import json
import random
from collections import Counter

DATA_FILE = "mathlib_massive_all.json"
SAMPLE_SIZE = 10000

def analyze_fat_tail():
    print(f"Loading {SAMPLE_SIZE} samples for Tactic Distribution Analysis...")
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    tactics = []
    count = 0
    
    for thm in raw:
        for step in thm['proof_steps']:
            tac = step['tactic']
            first_word = tac.split()[0] if tac else "NONE"
            tactics.append(first_word)
            count += 1
            if count >= SAMPLE_SIZE: break
        if count >= SAMPLE_SIZE: break
        
    c = Counter(tactics)
    total = sum(c.values())
    unique = len(c)
    
    print(f"\n[Stats]")
    print(f"Total Tactics Observed: {total}")
    print(f"Unique First Tokens: {unique}")
    
    top10 = c.most_common(10)
    print("\n[Top 10 Tactics]")
    coverage = 0
    for i, (tac, cnt) in enumerate(top10):
        pct = cnt / total * 100
        coverage += pct
        bar = "#" * int(pct/2)
        print(f"{i+1}. {tac:<15} {cnt:>4} ({pct:.1f}%) {bar}")
        
    print(f"\nTop 10 Coverage: {coverage:.1f}%")
    
    # Cumulative Distribution
    top50_cov = sum(cnt for _, cnt in c.most_common(50)) / total * 100
    print(f"Top 50 Coverage: {top50_cov:.1f}%")
    
    if coverage > 90:
        print(">> CONCLUSION: Trivial Distribution. (Fat Head)")
    elif coverage > 50:
        print(">> CONCLUSION: Standard Zipfian. (Manageable)")
    else:
        print(">> CONCLUSION: Heavy Tail. (Hard Problem)")
        
if __name__ == "__main__":
    analyze_fat_tail()
