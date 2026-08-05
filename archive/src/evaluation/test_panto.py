from pantograph import Server
import asyncio

async def test():
    server = Server(project_path=".")
    # Try a simple goal
    try:
        # We need to import Mathlib if we use Complex, etc.
        # But for a simple test:
        goal = "forall n : Nat, n + 0 = n"
        print(f"Starting goal: {goal}")
        state = await server.goal_start_async(goal)
        print(f"Goal started! State: {state.pp}")
        
        tactic = "rfl"
        print(f"Trying tactic: {tactic}")
        next_state = await server.goal_tactic_async(state, tactic)
        print("Success!")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    asyncio.run(test())
