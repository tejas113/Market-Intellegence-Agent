from langgraph.graph import StateGraph, END
from state import AgentState
from langgraph.checkpoint.memory import MemorySaver
from nodes import planner_node, fetcher_node, critic_node, writer_node

# 1. Initialize the Graph with our custom State
workflow = StateGraph(AgentState)

# 2. Add all the nodes we built
workflow.add_node("planner", planner_node)
workflow.add_node("fetcher", fetcher_node)
workflow.add_node("critic", critic_node)
workflow.add_node("writer", writer_node)

# 3. Define the routing logic function for the Critic
def route_critic(state: AgentState):
    feedback = state.get("critic_feedback", "")
    # If the Critic approved the data or we hit the retry limit
    if feedback == "APPROVED" or "Max revisions reached" in feedback:
        return "writer"
    # Otherwise, loop back to the Planner to generate new queries
    return "planner"

# 4. Connect the Nodes (The Edges)
workflow.set_entry_point("planner")
workflow.add_edge("planner", "fetcher")
workflow.add_edge("fetcher", "critic")

# Add the Conditional Edge
# This tells the graph: "After the Critic runs, use the route_critic function to decide where to go next."
workflow.add_conditional_edges(
    "critic",
    route_critic,
    {
        "writer": "writer",   # If route_critic returns "writer", go to the writer node
        "planner": "planner"  # If route_critic returns "planner", go back to the planner node
    }
)

# The Writer is the final step
workflow.add_edge("writer", END)

memory = MemorySaver()

# Compile the application with the checkpointer
app = workflow.compile(checkpointer=memory)
