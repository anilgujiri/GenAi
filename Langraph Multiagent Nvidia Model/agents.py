import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langgraph.prebuilt import create_react_agent
from tools import search_tool, weather_tool, webscrape_tool, rag_search

load_dotenv()

llm = ChatOpenAI(
    model="meta/llama-3.1-70b-instruct",
    openai_api_key=os.getenv("NVIDIA_API_KEY"),
    openai_api_base=os.getenv("NVIDIA_BASE_URL"),
)


@tool
def search(query: str):
    """
    Search the internet for recent information, news, facts, or updates.
    Use this tool whenever the user asks about:
    - latest news
    - recent updates
    - current events
    - factual lookup
    """
    return search_tool(query)


@tool
def weather(city: str):
    """
    Get the current weather for a city.
    Always use this tool when user asks about weather, temperature, forecast, climate.
    Input should be city name only (e.g. Mumbai, Delhi, London).
    """
    return weather_tool(city)


@tool
def scrape(url: str):
    """
    Extract text content from a webpage URL.
    Use when user provides URL or asks to read a webpage.
    """
    return webscrape_tool(url)


@tool
def rag(query: str):
    """Search uploaded documents for relevant context."""
    return rag_search(query)


tools = [search, weather, scrape, rag]


# ----------------------
# SUPERVISOR AGENT
# ----------------------
# Uses plain LLM (no tools needed) — we just parse its text output
supervisor_llm = llm  # no tools bound


# ----------------------
# PLANNER AGENT
# ----------------------
# Also plain LLM — outputs a text plan, no tool calls needed
planner_llm = llm  # no tools bound

PLANNER_SYSTEM = """
You are a planning agent.

Given the user's request, output a numbered plan of tool calls to make.

Available tools:
- weather(city: str)
- search(query: str)
- scrape(url: str)
- rag(query: str)

Rules:
1. Write steps using tool syntax
2. DO NOT call tools yourself
3. DO NOT explain your reasoning
4. Output numbered steps only

Examples:

User: weather in Mumbai
Plan:
1. weather("Mumbai")

User: latest AI news
Plan:
1. search("latest AI news")

User: summarize uploaded document
Plan:
1. rag("document summary")
"""

SUPERVISOR_SYSTEM = """
You are a supervisor agent.

Decide which agent should handle the task. Return ONLY one of these two words:

planner   → if task needs multi-step reasoning or a plan first
executor  → if task needs tools directly (search, weather, scraping, rag)
"""

# ----------------------
# EXECUTOR AGENT
# ----------------------
# create_react_agent from langgraph.prebuilt properly binds tools
# and handles the ReAct loop (Thought → Action → Observation → Answer)
EXECUTOR_SYSTEM = """
You are an execution agent with access to tools.

When the user's request (or an incoming plan) requires tool use, you MUST call
the appropriate tool(s). Do not answer from memory — always invoke a tool.

After receiving tool results, summarise the answer clearly for the user.
"""

executor_agent = create_react_agent(
    model=llm,
    tools=tools,
    prompt=EXECUTOR_SYSTEM,
)