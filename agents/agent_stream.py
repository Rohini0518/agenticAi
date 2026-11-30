from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent
from langfuse.langchain import CallbackHandler
from langchain.tools import tool
from tavily import TavilyClient
from pydantic import BaseModel
from langchain.messages import AIMessageChunk

class Answer_Format(BaseModel):
    answer:str
    confidance:float


langfuse_handler=CallbackHandler()
tavily_client=TavilyClient()

@tool
def tavily_web_search(query:str)->dict:
    """tavily tool for searching webb for latest info"""
    response=tavily_client.search(query=query)
    return response
    


def stream_agent():
    """agent to call"""
    
    agent=create_agent(
        model="gpt-6-luna",
         system_prompt=(
            "You are a helpful research assistant. "
            "Use the tavily_web_search tool to search the web "
            "when the user requests current information or web research. "
            "Base your answer on the search results."
        ),
         tools=[tavily_web_search],
         response_format=Answer_Format
        
    )
    
    for message, metadata in agent.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": "what is best two laptops under 50 thousand"
            }
        ]
    },
    config={"callbacks": [langfuse_handler]},
    stream_mode="messages"
    ):
      if isinstance(message, AIMessageChunk) and message.text:
          print(message.text, end="", flush=True)
  
     
    
stream_agent()

