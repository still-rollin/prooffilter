import json
import time

def fix_unicode():
    INPUT_FILE = "mathlib_massive_all.json"
    OUTPUT_FILE = "mathlib_massive_all.json" # Overwrite? yes
    
    print(f"Reading {INPUT_FILE}...")
    start = time.time()
    
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        print(f"Loaded {len(data)} items in {time.time()-start:.2f}s")
        
        print(f"Saving with unicode support (ensure_ascii=False)...")
        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            
        print("Done! File is now human-readable UTF-8.")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    fix_unicode()
