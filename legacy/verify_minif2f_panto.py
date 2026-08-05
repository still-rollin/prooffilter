import asyncio
import nest_asyncio
import json
from pantograph import Server

# Fix for Pantograph's self-invoking event loops
nest_asyncio.apply()

async def main():
    print("🚀 Initializing Pantograph Server for miniF2F Verification...")
    server = Server(project_path=".")
    
    try:
        # MiniF2F mathd_algebra_182: 7 * (3 * y + 2) = 21 * y + 14
        # We need to include variables in forall for a standalone goal
        goal_text = "forall y : ℂ, 7 * (3 * y + 2) = 21 * y + 14"
        print(f"Goal: {goal_text}")
        
        state = await server.goal_start_async(goal_text)
        print(f"Goal Started (State {state.state_id})")
        print(f"Current State:\n{str(state)}")
        
        # Human Proof for this is "ring"
        # We need to intro y first
        print("\nApplying tactic: 'intro y'...")
        state = await server.goal_tactic_async(state, "intro y")
        print(f"Current State:\n{str(state)}")
        
        print("\nApplying tactic: 'ring'...")
        result = await server.goal_tactic_async(state, "ring")
        
        if result.is_solved:
            print("Successfully solved via Pantograph! 🎉")
        else:
            print(f"Tactic applied. Remaining goals:\n{str(result)}")
            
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
