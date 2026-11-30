import os
import json
# import re

from dotenv import load_dotenv
load_dotenv()
from langchain.agents import create_agent

agent=create_agent(
    model="gpt-6-luna",
    system_prompt="you are helpful assistant provide required infromation",
    
)