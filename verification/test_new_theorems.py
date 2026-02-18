import json
from pantograph.server import Server
import sys

# Load theorems
with open("algebra_theorems_source.json", 'r') as f:
    theorems = json.load(f)

print(f"Loaded {len(theorems)} theorems.")

# Setup Pantograph (assumes cached project or creates one)
# Use the cached Mathlib repo directly!
PROJECT_PATH = "/Users/ayaansiddiqui/.cache/lean_dojo/leanprover-community-mathlib4-9837ca9d65d9de6fad1ef4381750ca688774e608/mathlib4_d" 

print("Starting Pantograph server...")
server = Server(project_path=PROJECT_PATH)

valid_count = 0
for i, thm in enumerate(theorems[:10]): # Check first 10
    print(f"\nTesting {thm['name']}...")
    stmt = thm['stmt']
    print(f"Stmt: {stmt}")
    
    try:
        # Check if we can start a goal state with this statement
        # We wrap in 'example' to safely test
        # But server.goal_start takes the type directly usually
        state = server.goal_start(stmt)
        if hasattr(state, 'error') and state.error:
             print(f"❌ Failed: {state.error}")
        else:
             print("✅ Success!")
             valid_count += 1
    except Exception as e:
        print(f"❌ Exception: {e}")

print(f"\n{valid_count}/10 valid self-contained statements.")
server._close()
