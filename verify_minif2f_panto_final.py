import asyncio
import nest_asyncio
import json
import os
from pantograph import Server

nest_asyncio.apply()

async def main():
    # Use the algebra_subset environment where Mathlib is actually built
    PROJECT_PATH = "envs/algebra_subset"
    
    print(f"🚀 Initializing Pantograph Server in {PROJECT_PATH}...")

    # We use Mathlib since it's confirmed to be in LEAN_PATH there
    server = Server(project_path=PROJECT_PATH, imports=["Mathlib"])
    
    try:
        # MiniF2F mathd_algebra_182: 7 * (3 * y + 2) = 21 * y + 14
        # Testing with Real numbers
        goal_text = "forall y : Real, 7 * (3 * y + 2) = 21 * y + 14"
        print(f"Goal: {goal_text}")
        
        state = await server.goal_start_async(goal_text)
        print(f"Goal Started (State {state.state_id})")
        
        print("\nApplying tactic: 'intro y'...")
        state = await server.goal_tactic_async(state, "intro y")
        print(f"Current State:\n{str(state)}")
        
        print("\nApplying tactic: 'ring'...")
        result = await server.goal_tactic_async(state, "ring")
        
        if result.is_solved:
            print("\nSuccessfully solved via Pantograph with Mathlib! 🎉")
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
