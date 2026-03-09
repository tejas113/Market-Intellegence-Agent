import uuid
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from graph import app as agent_app  # Rename to avoid conflict with FastAPI's 'app'

# 1. Initialize the FastAPI application
app = FastAPI(
    title="Market Intelligence Agent API",
    description="An autonomous, self-correcting research agent powered by LangGraph.",
    version="1.0.0"
)

# 2. Define the expected input from the user
class ResearchRequest(BaseModel):
    prompt: str
    thread_id: str = None  # Optional: Let the user provide a session ID, or we generate one

# 3. Define the main research endpoint
@app.post("/research")
async def conduct_research(request: ResearchRequest):
    try:
        # Generate a unique thread ID if the user didn't provide one
        session_id = request.thread_id or str(uuid.uuid4())
        
        # Initialize the starting state
        initial_state = {
            "user_prompt": request.prompt,
            "search_queries": [],
            "scraped_content": [],
            "critic_feedback": "",
            "revision_count": 0,
            "final_report": ""
        }
        
        print(f"🎯 Starting research API call. Thread ID: {session_id}")
        
        # Configure the memory checkpointer for this specific API request
        config = {"configurable": {"thread_id": session_id}}
        
        # Invoke the graph synchronously
        # invoke() runs the whole loop until it hits the END node
        final_state = agent_app.invoke(initial_state, config=config)
        
        # Return the final output as a clean JSON response
        return {
            "status": "success",
            "thread_id": session_id,
            "revisions_required": final_state.get("revision_count", 0),
            "report": final_state.get("final_report", "No report generated.")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))