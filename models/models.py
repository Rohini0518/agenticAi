from langchain.agents import create_agent
from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langfuse.langchain import CallbackHandler

langfuse_handler=CallbackHandler()


model=init_chat_model(
    model="gpt-6-luna",
    temperature=1,
    # max_token=100
)

response=model.invoke("I like your beautiful eyes",
                      config={
                              "callbacks":[langfuse_handler]
                          })

print(f"Response from model -{response}")

