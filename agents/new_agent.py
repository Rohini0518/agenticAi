from dotenv import load_dotenv
load_dotenv()
import boto3
from langfuse.langchain import CallbackHandler
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph_checkpoint_aws import DynamoDBSaver
from tavily import TavilyClient
from langchain.agents.middleware import before_agent
from langchain.agents.middleware import SummarizationMiddleware


langfuse_handler=CallbackHandler()
tavily_client=TavilyClient()
check_pointer=DynamoDBSaver(
    table_name="checkpointers-nitai-v2",
    region_name="ap-southeast-2"
)



@tool 
def tavily_web_search(query:str)-> dict:
    """Search the web for information using Tavily."""

    response=tavily_client.search(
        query=query, 
    )
    
    return response
   
@tool
def research(query:str)->str:
    """this is research tool it will do research on topic given to it"""
    response=reasearch_Agent.invoke(
            {
                "messages":[{
                    "role":"user",
                    "content":query
                }]
            }
        )
    return response["message"][-1].content 


@before_agent
def log_before(state, runtime):
    print("Agent started!")  
    print(len(state["messages"]))   # ← here, state exists
 
       
@tool
def calculator(expression:str)->str:  
    """calculator tool it will do calculation on a given expresseion"""
    response=calculator_agent.invoke(
        {
            "messages":[{
                "role":"user",
                "content":expression
            }]
        }
    )
    return response["message"][-1].content
 
#research agent -multi agent already created for dynamodb this is another one
reasearch_system_prompt="do reaserch on given topic"
reasearch_Agent=create_agent(
    model="gpt-6-luna",
    system_prompt=reasearch_system_prompt,
    tools=[research],
    middleware=[log_before]
     ) 
# calculator agent
calculator_system_prompt="do calculations on given expressions"

calculator_agent=create_agent(
     model="gpt-6-luna",
        system_prompt=calculator_system_prompt,
        tools=[calculator]
    ) 

config={
            "callbacks":[langfuse_handler],
            "configurable":{
                "thread_id":"rho-01"
            }
        }

supervisor_system_prompt="this is supervisor agent"
def main():
    dynamodb=boto3.client(
        "dynamodb",
        region_name="ap-southeast-2"
    )
    
    # print(f"list of tables in dynamodb {dynamodb}")
    # print("dynamo-list::",dynamodb.list_tables())
    agent=create_agent(
        model="gpt-6-luna",
        system_prompt="you are helpful assistant and answer what ever user query in short and simple and every time greet user with name which is in memory",
        tools=[tavily_web_search],
        checkpointer=check_pointer,
        middleware=[log_before, SummarizationMiddleware(
        model="gpt-6-luna",
        trigger=("tokens", 300),
        keep=("messages", 10)
    )]
    )

    
    agent_response=agent.invoke(
        {
            "messages":{
                "role":"user",
                "content":"what is 4+4"
            }
        },
        config=config
    )

    state=agent.get_state(config)
    
    for message in state.values.get("messages",[]):
        print(f"{message.type}:{message.content}")

    print(f"agent_response{agent_response["messages"][-1].content}")
    supervisor_agent=create_agent(
       model="gpt-6-luna" ,
       system_prompt=supervisor_system_prompt,
       tools=[research,calculator],
       middleware=[]
    )
    
    
main()   