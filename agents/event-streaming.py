
from dotenv import load_dotenv
load_dotenv()
import json

from langchain.agents import create_agent
from langchain.tools import tool
from tavily import TavilyClient
from langfuse.langchain import CallbackHandler
tavily_client = TavilyClient()
langfuse_handler=CallbackHandler()

@tool
def tavily_web_search(query: str) -> dict:
    """Search the web for latest information."""
    return tavily_client.search(query=query)


def event_streaming():

    agent = create_agent(
        model="gpt-6-luna",
        tools=[tavily_web_search],
        system_prompt=(
            "You are a helpful research assistant. "
            "Use Tavily to search for current information."
                "Never answer without using the tool."

        )
        
    )

    stream = agent.stream_events(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Search for the latest LangChain updates."
                }
            ]
        },
        version="v3",
          config={
                "callbacks": [langfuse_handler]
            }
    )

    print("\n--- MODEL STREAM ---\n")


    for name, item in stream.interleave("messages", "tool_calls"):

        if name == "tool_calls":
            print("\n\n--- TAVILY SEARCH ---")
            print("Tool:", item.tool_name)
            print("Query:", item.input.get("query"))

            if item.output:
                data = item.output

                if isinstance(data, str):
                    data = json.loads(data)

                for i, result in enumerate(data.get("results", []), 1):
                    print(f"\nResult {i}")
                    print("Title:", result.get("title"))
                    print("URL:", result.get("url"))
                    print("Content:", result.get("content", "")[:200])

        elif name == "messages":
            for delta in item.text:
                print(delta, end="", flush=True)



event_streaming()
