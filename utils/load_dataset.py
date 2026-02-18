import json
import os

# Find the directory
base_path = "raid/data/"
# Just grab the first one found
possible_dirs = [d for d in os.listdir(base_path) if d.startswith("lean4-example_")]
if not possible_dirs:
    print("No dataset found!")
    exit(1)

path = os.path.join(base_path, possible_dirs[0], "random/train.json")

print(f"Loading from: {path}")

with open(path) as f:
    data = json.load(f)

print("Total examples:", len(data))
if len(data) > 0:
    print("\nExample theorem:\n")
    print(data[0]["theorem_statement"])
    print("\nTactics used:\n")
    # tactis might be under "traced_tactics" based on my cat output
    print(data[0].get("traced_tactics", "No tactics key found"))
