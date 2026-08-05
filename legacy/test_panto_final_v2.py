import asyncio
import nest_asyncio
import json
from pantograph import Server

# Allow nested event loops for Pantograph's sync decorators
nest_asyncio.apply()

async def main():
    print("🚀 Initializing Pantograph Server...")
    # project_path "." should contain lakefile.lean and lean-toolchain
    server = Server(project_path=".")
    
    try:
        goal_text = "forall n : Nat, n + 0 = n"
        print(f"Starting goal: {goal_text}")
        
        # Start the goal
        state = await server.goal_start_async(goal_text)
        print(f"Goal started! State ID: {state.state_id}")
        
        # GoalState uses __str__ to represent the pretty-printed goal
        print(f"Current Goal:\n{str(state)}")
        
        # Apply 'rfl'
        tactic = "rfl"
        print(f"Applying tactic: '{tactic}'...")
        result_state = await server.goal_tactic_async(state, tactic)
        
        # Check if solved
        if result_state.is_solved:
            print("Successfully solved via Pantograph! 🎉")
        else:
            print(f"Tactic applied. Remaining goals:\n{str(result_state)}")
            
    except Exception as e:
        print(f"Pantograph Error: {type(e).__name__}: {e}")
    finally:
        # Cleanup
        if server.proc:
            server.proc.terminate()
            print("Server closed.")

if __name__ == "__main__":
    asyncio.run(main())
