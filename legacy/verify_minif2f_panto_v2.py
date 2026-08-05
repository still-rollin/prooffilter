import asyncio
import nest_asyncio
import json
from pantograph import Server

# Fix for Pantograph's self-invoking event loops
nest_asyncio.apply()

async def list_imports(server):
    # This is a helper to verify what's available
    print("\nChecking available modules...")
    try:
        catalog = await server.env_catalog_async()
        print(f"Catalog size: {len(catalog)} symbols")
        # Check for Complex numbers
        complex_syms = [s for s in catalog if "Complex" in s][:5]
        print(f"Sample Complex symbols: {complex_syms}")
    except Exception as e:
        print(f"Catalog error: {e}")

async def main():
    print("🚀 Initializing Pantograph Server with Mathlib...")

    # We MUST include Mathlib in imports to use complex numbers (ℂ) and ring
    # Some Pantograph setups might need full path or just "Mathlib"
    server = Server(project_path=".", imports=["Mathlib"])
    
    try:
        # MiniF2F mathd_algebra_182: 7 * (3 * y + 2) = 21 * y + 14
        # Using "Complex" instead of "ℂ" if notation is missing
        goal_text = "forall y : Real, 7 * (3 * y + 2) = 21 * y + 14"
        print(f"Goal: {goal_text}")
        
        state = await server.goal_start_async(goal_text)
        print(f"Goal Started (State {state.state_id})")
        
        # Human Proof for this is "ring"
        print("\nApplying tactic: 'intro y'...")
        state = await server.goal_tactic_async(state, "intro y")
        print(f"Current State:\n{str(state)}")
        
        print("\nApplying tactic: 'ring'...")
        result = await server.goal_tactic_async(state, "ring")
        
        if result.is_solved:
            print("\nSuccessfully solved via Pantograph! 🎉")
        else:
            print(f"\nTactic applied but not solved. Remaining goals:\n{str(result)}")
            
    except Exception as e:
        print(f"\nPantograph Error: {type(e).__name__}")
        if hasattr(e, 'messages'):
            for m in e.messages:
                print(f"Lean Error: {m.data}")
        else:
            print(f"Error Detail: {e}")
    finally:
        if server.proc: server.proc.terminate()
        print("\nServer closed.")

if __name__ == "__main__":
    asyncio.run(main())
