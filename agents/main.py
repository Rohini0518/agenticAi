from dotenv import load_dotenv

load_dotenv()
import os
import httpx
print("API Key loaded:", bool(os.getenv("OPENAI_API_KEY")))
# create agent with langchain
from langchain.agents import create_agent
from langfuse.langchain import CallbackHandler  #initialize lanfuse callbackhandler for langchain sdk for tracing
from langchain.tools import tool
# this tool become decorator 
from tavily import TavilyClient
from pydantic import BaseModel

langfuse_handler= CallbackHandler()
tavily_cilent=TavilyClient()

class Answer(BaseModel):
    answer:str
    confidence:float

# cretae tool with langchain decorators @tool decorator--if need watch nitmonk decorator in python video
# weather=tool(weather) same as @tool def weather..so here the weather function is wrapeed inside tool so first tool will execute then weather will


@tool(description="this function will take location as parameter and return the wheather in that location info")
def weather(location:str)-> str:
    
    weather_api_key=os.getenv("OPENWEATHER_API_KEY")
    if not weather_api_key:
        return "OpeWeather key is missing"
    
    url = "https://api.openweathermap.org/data/2.5/weather"
    
    params={
        "q": location,
        "appid":  weather_api_key,
        "units": "metric"
    }
    
    try:
        response=httpx.get(url,params=params,timeout=10)
        response.raise_for_status()
        
        data=response.json()
        return (
                    f"Temperature: {data['main']['temp']}°C\n"
                    f"Feels like: {data['main']['feels_like']}°C\n"
                    f"Humidity: {data['main']['humidity']}%\n"
                    f"Condition: {data['weather'][0]['description']}"
                )
    except httpx.HTTPStatusError as e:
        return f"Weather API error: {e.response.status_code}"
    except httpx.ReadError:
        return "Unable to connect to the weather service."

        
# add tavily search as a tool for our agent

@tool 
def tavily_web_search(query:str)-> dict:
    """Search the web for information using Tavily."""

    response=tavily_cilent.search(
        query=query, 
    )
    answer={
            "title":[],
            "response":[]
        }
    for result in response.get("results", []):
        answer["title"].append(result.get("title", ""))
        answer["response"].append(result.get("content", ""))

    return answer    

# create tool without langchain means just a method -search
# Python type hints --query: str → What type of input we expect.---> str → What type of output we expect.

def search(query:str)-> str: 
    """Search for information based on the given query."""
    return f"This is the search result for {query}"
 
def main():
    
    agent=create_agent(
        model="gpt-6-luna",
        system_prompt="you are helpful assistant and answer what ever user query in short and simple",
        tools=[tavily_web_search, weather],
        response_format=Answer
        
    )
    # integrate lngfuse

    agent_response=agent.invoke({
        "messages":[
            {
                "role":"user",
                "content":"explian about langchain"
            }
        ]
        },
         config={
        "callbacks": [langfuse_handler]
    }
    )
    
    print(f"Agent-Response {agent_response["structured_response"]}")
    # print(agent_response["messages"][-1].content)
    # print(f"agent-response,{agent_response}")
    # print("agent-response",agent_response) //both gives same output

    # Yes! 💯 Exactly.
    # - Python: f"Hello {name}" 
    # - JavaScript: `Hello ${name}`


print(__name__)
if __name__ == "__main__":
    main()
    
    
# research agent -complete

