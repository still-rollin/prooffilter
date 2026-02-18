import json
import re
import random
from collections import Counter

DATA_FILE = "mathlib_massive_all.json"

def extract_lemmas(tactic):
    # Regex for "rw [foo, bar]"
    # or "rewrite [foo]"
    match = re.search(r'(?:rw|rewrite)\s*\[(.*?)\]', tactic)
    if not match: return []
    
    # Split by comma, strip whitespace
    content = match.group(1)
    lemmas = [l.strip() for l in content.split(',')]
    
    # Remove obvious noise (digits, arrows)
    clean = []
    for l in lemmas:
        if "->" in l or "\u2190" in l: continue # direction arrows
        if l.isdigit(): continue
        if not l: continue
        clean.append(l)
        
    return clean

def analyze_rw():
    print("Loading samples for RW complexity analysis...")
    try:
        with open(DATA_FILE, 'r') as f:
            raw = json.load(f)
            random.shuffle(raw)
    except: return

    lemmas = []
    rw_count = 0
    total_steps = 0
    
    for thm in raw:
        for step in thm['proof_steps']:
            tac = step['tactic']
            total_steps += 1
            
            if tac.startswith("rw ") or tac.startswith("rewrite "):
                rw_count += 1
                extracted = extract_lemmas(tac)
                lemmas.extend(extracted)
                
            if len(lemmas) > 10000: break
        if len(lemmas) > 10000: break
        
    c = Counter(lemmas)
    total_lemmas = sum(c.values())
    unique_lemmas = len(c)
    
    print(f"\n[RW Complexity]")
    print(f"Total Proof Steps Scanned: {total_steps}")
    print(f"Total RW Tactics Found: {rw_count}")
    print(f"Total Lemma References Extracted: {total_lemmas}")
    print(f"Unique Lemmas Referenced: {unique_lemmas}")
    
    ratio = unique_lemmas / total_lemmas if total_lemmas else 0
    print(f"Uniqueness Ratio (Diversity): {ratio*100:.1f}%")
    
    print("\n[Top 10 Lemmas used in RW]")
    top10_cov = 0
    for i, (l, cnt) in enumerate(c.most_common(10)):
        pct = cnt/total_lemmas*100
        top10_cov += pct
        print(f"{i+1}. {l:<25} {cnt:>4} ({pct:.1f}%)")
        
    print(f"\nTop 10 Coverage: {top10_cov:.1f}%")
    
    # Tail
    singletons = sum(1 for cnt in c.values() if cnt == 1)
    print(f"Lemmas used EXACTLY ONCE: {singletons} ({singletons/unique_lemmas*100:.1f}% of vocabulary)")
    
    if singletons/unique_lemmas > 0.5:
        print(">> CONCLUSION: EXTREME LONG TAIL. Model must memorize or generalize from names.")
    else:
        print(">> CONCLUSION: Standard Dense Vocab.")

if __name__ == "__main__":
    analyze_rw()
