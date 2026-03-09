import os
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from state import AgentState 
from tavily import TavilyClient
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables (API Keys)
load_dotenv()

# 1. Define the exact structure we want the LLM to output
class SearchPlan(BaseModel):
    queries: List[str] = Field(description="A list of 3-5 highly specific search queries to gather market intelligence.")

# 2. Initialize the LLM and bind the structured output
# Using a low temperature for more deterministic, factual planning
# We use gemini-1.5-pro because the Planner needs strong reasoning skills
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
structured_planner_llm = llm.with_structured_output(SearchPlan)

# 3. Create the Planner Node function
def planner_node(state: AgentState):
    print("---PLANNER NODE ACTIVE---")
    user_prompt = state["user_prompt"]
    feedback = state.get("critic_feedback", "")
    
    # Base instructions for the agent
    system_msg = (
        "You are an expert market research director. Your job is to break down "
        "the user's request into 3-5 highly targeted web search queries. "
        "Focus on finding recent data, company reports, and credible market analysis."
    )
    
    # The Self-Correction Engine: If the Critic sent us back, adjust the strategy
    if feedback:
        print(f"Applying Critic Feedback: {feedback}")
        system_msg += f"\n\nCRITICAL FEEDBACK FROM PREVIOUS SEARCHES:\n{feedback}\n"
        system_msg += "Adjust your new search queries to address this specific feedback and avoid repeating mistakes."
        
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", "Research Target: {prompt}")
    ])
    
    # Create the chain and invoke it
    chain = prompt_template | structured_planner_llm
    result = chain.invoke({"prompt": user_prompt})
    
    # Return the dictionary to update our AgentState
    return {"search_queries": result.queries}


# Initialize Tavily client (Ensure TAVILY_API_KEY is in your .env file)
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

# 4. Create the Fetcher Node function
def fetcher_node(state: AgentState):
    print("---FETCHER NODE ACTIVE---")
    queries = state["search_queries"]
    
    # We will store the new findings in a list
    new_scraped_data = []

    for query in queries:
        print(f"Executing search: {query}")
        try:
            # search_depth="advanced" tells Tavily to scrape the full page content
            # max_results limits how many pages we read per query to save time/tokens
            response = tavily_client.search(
                query=query, 
                search_depth="advanced", 
                include_raw_content=True,
                max_results=2 
            )
            
            # Extract and format the raw text from the results
            for result in response.get("results", []):
                url = result.get("url")
                # Prefer raw_content (full page), fallback to snippet content
                content = result.get("raw_content", result.get("content", "No content found."))
                
                if content:
                    # Truncate content slightly to prevent blowing up the LLM context window later
                    # In a massive enterprise system, this is where you'd send data to a Vector DB
                    formatted_chunk = f"SOURCE: {url}\nDATA: {content[:3000]}\n"
                    new_scraped_data.append(formatted_chunk)
                    
        except Exception as e:
            print(f"API Error on query '{query}': {e}")
            # Crucial: We log the error into the state so the Critic knows a search failed!
            new_scraped_data.append(f"SEARCH FAILED FOR: {query}. Reason: {str(e)}")

    # We return a dictionary mapping to the state key. 
    # Because 'scraped_content' uses operator.add in state.py, this list appends to existing data!
    return {"scraped_content": new_scraped_data}




# 5. Define the exact structure for the Critic's evaluation
class DataGrade(BaseModel):
    is_satisfactory: bool = Field(description="True if the data sufficiently answers the user prompt, False otherwise.")
    feedback: str = Field(description="If False, give specific instructions on what is missing or what needs to be searched next. If True, output 'All good'.")

# Initialize the Critic LLM (using a stricter temperature for evaluation)
critic_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0).with_structured_output(DataGrade)

# 6. Create the Critic Node function
def critic_node(state: AgentState):
    print("---CRITIC NODE ACTIVE---")
    user_prompt = state["user_prompt"]
    scraped_content = state["scraped_content"]
    revision_count = state.get("revision_count", 0)
    
    # Check if we have hit our safeguard limit
    if revision_count >= 3:
        print("---MAX REVISIONS REACHED. FORCING APPROVAL---")
        return {
            "critic_feedback": "Max revisions reached. Proceeding with available data.",
            "revision_count": revision_count + 1
        }
    
    system_msg = (
        "You are a strict Data Quality Evaluator. Your job is to look at the user's original request "
        "and the data scraped from the web. You must determine if the scraped data contains enough "
        "factual, relevant information to write a comprehensive intelligence report.\n\n"
        "If the data is filled with paywall notices, errors, or is completely irrelevant, mark 'is_satisfactory' as False "
        "and write highly specific instructions in 'feedback' on what the Planner should search for next.\n"
        "If the data is sufficient, mark 'is_satisfactory' as True."
    )
    
    # Compile the context for the LLM
    # We join the list of scraped chunks into one massive string for evaluation
    context_string = "\n\n".join(scraped_content)
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", "ORIGINAL PROMPT: {prompt}\n\nSCRAPED DATA:\n{data}")
    ])
    
    chain = prompt_template | critic_llm
    evaluation = chain.invoke({"prompt": user_prompt, "data": context_string})
    
    print(f"Critic Verdict: {'PASS' if evaluation.is_satisfactory else 'FAIL'}")
    print(f"Critic Feedback: {evaluation.feedback}")
    
    # We return the feedback to update the state, and increment the revision counter
    return {
        "critic_feedback": evaluation.feedback if not evaluation.is_satisfactory else "APPROVED",
        "revision_count": revision_count + 1
    }


# 7. Create the Writer Node function
def writer_node(state: AgentState):
    print("---WRITER NODE ACTIVE---")
    user_prompt = state["user_prompt"]
    scraped_content = state["scraped_content"]
    
    system_msg = (
        "You are an expert market intelligence analyst. Your task is to write a comprehensive, "
        "well-structured Markdown report based ONLY on the provided scraped data. "
        "Do not invent or hallucinate information. If the data is sparse, state that clearly.\n\n"
        "Use clear headings, bullet points, and cite the sources provided in the data."
    )
    
    context_string = "\n\n".join(scraped_content)
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_msg),
        ("user", "USER REQUEST: {prompt}\n\nVALIDATED DATA:\n{data}")
    ])
    
    # We use the standard LLM here, no need for structured JSON output
    writer_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
    chain = prompt_template | writer_llm
    
    report = chain.invoke({"prompt": user_prompt, "data": context_string})
    
    # Update the state with the final report
    return {"final_report": report.content}