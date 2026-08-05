import asyncio
import nest_asyncio
from pantograph import Server

# Allow nested event loops since pantograph's Server __init__ 
# uses to_sync decorators which call loop.run_until_complete()
nest_asyncio.apply()

async def main():
    # project_path needs to be where lean-toolchain and lakefile.lean are
    server = Server(project_path=".")
    try:
        # Start a simple goal
        state = await server.goal_start_async("forall n : Nat, n + 0 = n")
        print(f"Goal started! State ID: {state.state_id}")
        print(f"Goal Text: {state.pp}")
        
        # Apply rfl
        print("Applying 'rfl'...")
        result = await server.goal_tactic_async(state, "rfl")
        
        # Check if solved
        if result.is_solved:
            print("Successfully solved via Pantograph! 🎉")
        else:
            print(f"Tactic applied but not solved. Final state: {result.pp}")
            
    except Exception as e:
        print(f"Pantograph Error: {e}")
    finally:
        # Assuming there is a close method to cleanup the REPL process
        # await server.close() 
        pass

if __name__ == "__main__":
    asyncio.run(main())
