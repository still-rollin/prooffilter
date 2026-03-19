from pantograph.server import Server
from lean_dojo_v2.prover import ExternalProver
import os

def main():
    # Helper to check for API Key generally
    if "DEEPSEEK_API_KEY" not in os.environ and "OPENAI_API_KEY" not in os.environ:
        print("Warning: No API key found in environment variables. Prover (LLM) might fail.")

    goal = "∀ {p q : Prop}, p ∧ q → q ∧ p"
    print(f"Goal: {goal}")

    # Initialize Server
    print("Initializing Server...")
    # Pointing to the lean project root if needed, but defaults might work if run from project root
    server = Server(project_path=".") 

    # Initialize Prover
    print("Initializing ExternalProver...")
    prover = ExternalProver()   # uses DeepSeek-Prover API by default

    print("Searching for proof...")
    try:
        result, tactics = prover.search(server=server, goal=goal)
        print("Result:", result)
        print("Tactics:", tactics)
    except Exception as e:
        print(f"Error during search: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
