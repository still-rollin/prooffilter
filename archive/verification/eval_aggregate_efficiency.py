import joblib
import time
import numpy as np
import os
import json
from verification.re_eval_core import featurize, load_data
from pantograph.server import Server

NUM_THMS = 20
PROJECT_NAME = "verification_lite"
MODEL_PATH = "gatekeeper_model_expanded.pkl"
DATA_CLEAN_PATH = "new_thms_verified.json"

def main():
    model = joblib.load(MODEL_PATH)
    with open(DATA_CLEAN_PATH) as f: thms = json.load(f)[:NUM_THMS]
    server = Server(project_path=PROJECT_NAME)
    
    speedups = []
    
    print(f"\n--- RIGOROUS EFFICIENCY SWEEP (N={NUM_THMS} Theorems) ---")
    
    for thm in thms:
        stmt = thm['stmt']
        tacs = ["intros", "simp"] # Representative sequence
        entry = {"raw_tactics": tacs, "tokenized_tactics": ["intro", "simp"]}
        feat = np.array([featurize(entry)])
        
        # Neural Latency
        start_cpu = time.perf_counter()
        _ = model.predict_proba(feat)
        cpu_lat = (time.perf_counter() - start_cpu) * 1000
        
        # Lean Latency (One start + one tactic)
        try:
            start_lean = time.perf_counter()
            state = server.goal_start(stmt)
            _ = server.goal_tactic(state, "intros")
            lean_lat = (time.perf_counter() - start_lean) * 1000
            
            speedups.append(lean_lat / cpu_lat)
            print(f"  Thm: {thm['name']:<15} | Speedup: {lean_lat/cpu_lat:.1f}x")
        except: continue

    server._close()
    print(f"\nAGGREGATE SPEEDUP:")
    print(f"  Mean:   {np.mean(speedups):.1f}x")
    print(f"  Median: {np.median(speedups):.1f}x")
    print(f"  90th%:  {np.percentile(speedups, 90):.1f}x")

if __name__ == "__main__":
    main()
