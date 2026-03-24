import asyncio
from pantograph import Server

async def main():
    # project_path needs to be where lean-toolchain and lakefile.lean are
    # Using "." assuming the current folder is a valid Lean project
    server = Server(project_path=".")
    try:
        # Start a simple goal
        # Note: server.start() is already called in __init__ for some versions,
        # but the lib might require direct await for goal_start_async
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
            print("Tactic applied but not solved.")
            
    except Exception as e:
        print(f"Pantograph Error: {e}")
    finally:
        # Assuming there is a close method to cleanup the REPL process
        # await server.close() 
        pass

if __name__ == "__main__":
    # In some pantograph versions, Server() init might try to run its own loop.
    # If using jupyter or certain environments, nest_asyncio might be needed.
    # For a clean script, just run the coroutine.
    asyncio.run(main())
