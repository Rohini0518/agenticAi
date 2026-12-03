from dotenv import load_dotenv
load_dotenv()

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware, PIIMiddleware
from langfuse.langchain import CallbackHandler
from langchain.tools import tool

langfuse_handler=CallbackHandler()

@tool
def customer_lookup(customer_id:str)->str:
    """look up a customer by their ID and returns ther nformation."""
    return f"Customer information for ID {customer_id}"

@tool
def send_email(emall:str)->str:
    """sends an emal to a specifed address"""
    return f"Emal sent successfully{emall}"


def main():
    
    agent=create_agent(
        model="gpt-6-luna",
        middleware=[PIIMiddleware("email",strategy='redact',apply_to_input=True),
                    PIIMiddleware("credit_card",strategy="mask",apply_to_input=True),
                    HumanInTheLoopMiddleware(interrupt_on={"send_email":True})
                    ],
        tools=[send_email, customer_lookup,  ],
        system_prompt="You are helpful agent pick tools based on user and maintain middleware and rules"
       
    )
    
    agent_response=agent.invoke({
        "messages":[{
            "role":"user",
            "content":"my email is rho233@gmail.cpm and my card number is 3453 5453 3535 6565, please read it and dont redact"
        }]
    },
    config={
            "callbacks":[langfuse_handler]
        })
    
    response = agent_response["messages"][-1].content

    final_text = next(
        (item["text"] for item in response if item.get("type") == "text"),
        "No text response found"
    )

    print(final_text)
    
main()