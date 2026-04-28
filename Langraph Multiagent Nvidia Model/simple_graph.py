from langgraph.graph import StateGraph, END
from typing import TypedDict
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="meta/llama3-70b-instruct",
    openai_api_key=os.getenv("NVIDIA_API_KEY"),
    openai_api_base=os.getenv("NVIDIA_BASE_URL"),
)

# Define state
class AgentState(TypedDict):
    input: str
    output: str

# Node function
def call_model(state: AgentState):
    response = llm.invoke(state["input"])
    return {"output": response.content}

# Build graph
graph = StateGraph(AgentState)

graph.add_node("llm_node", call_model)

graph.set_entry_point("llm_node")

graph.add_edge("llm_node", END)

app = graph.compile()

# Run graph
result = app.invoke({"input": "What is LangGraph?"})

print(result['output'])