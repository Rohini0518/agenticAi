from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool
from tavily import TavilyClient
from pydantic import BaseModel

lanfuse_handler=CallbackHandler()
tavily_client=TavilyClient()

config={
    "configurable":{"thread_id":"1"},
    "callbacks":[lanfuse_handler]
}

class Answer(BaseModel):
    answer:str
    confidence:float
    
@tool 
def tavily_search(query:str)->dict:
    """Search the web for information using Tavily."""
    answer={
        "title":[],
        "response":[]
    }
    response=tavily_client.search(
        query=query,
        search_depth="advanced"
    )
    return response

system_prompt = """You are a helpful assistant and answer all user query.

You have access to the following tools:

<tools>
1. Tavily Web Search Tool: This tool allows you to perform web searches using the Tavily API.
You can use this tool to find information on the internet. To use this tool, you need to provide a query string as input.

The tool will return the search results from the Tavily API, which you can then use to answer user queries. The search results will include relevant information.

To use the Tavily Web Search Tool, you can call the function `tavily_web_search(query: str) -> dict`, where `query` is the search query string.

</tools>
"""

def short_memory():
        agent =create_agent(
                    model="gpt-6-luna",
                    system_prompt=system_prompt,
                    tools=[tavily_search] ,
                    response_format=Answer,
                     checkpointer=InMemorySaver()                
        )
        
        agent_response=agent.invoke(
            {
                "messages":[
                    { "role":"user",
                     "content":"who win the tamilnaidu elections in 2026,who is new CM"
                    } 
                ]
            },
            config=config
        )
        print(f"Agent-Response {agent_response["structured_response"]}")


short_memory()