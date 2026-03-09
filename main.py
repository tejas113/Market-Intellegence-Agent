from graph import app

def run_agent():
    test_prompt = "anylyze the top 5 countries high in military power all navy,land and airforce...."
    
    initial_state = {
        "user_prompt": test_prompt,
        "search_queries": [],
        "scraped_content": [],
        "critic_feedback": "",
        "revision_count": 0,
        "final_report": ""
    }
    
    print(f"🎯 Starting the Market Intelligence Agent for: '{test_prompt}'\n")
    print("-" * 40)
    
    # NEW: Create a configuration with a thread_id for the memory saver
    config = {"configurable": {"thread_id": "1"}} 
    
    # UPDATED: Pass the config into the stream
    for output in app.stream(initial_state, config=config):
        for node_name, state_update in output.items():
            print(f"✅ Finished node: {node_name}")
            if node_name == "critic":
                print(f"   Feedback: {state_update.get('critic_feedback')}")
            print("-" * 40)
            
    # UPDATED: Pass the config to get_state so it retrieves the correct memory
    final_state = app.get_state(config).values
    
    print("\n\n" + "="*50)
    print("📈 FINAL INTELLIGENCE REPORT")
    print("="*50 + "\n")
    print(final_state.get("final_report", "No report generated."))

if __name__ == "__main__":
    run_agent()