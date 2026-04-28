"""
supervisor_graph.py
===================
THE MAIN ORCHESTRATOR — built with LangGraph.

Architecture:
                     ┌─────────────────────┐
   User Query ──────▶│   SUPERVISOR NODE   │
                     │  (routes to agents) │
                     └──────────┬──────────┘
                                │
              ┌─────────────────┼──────────────────┐
              ▼                 ▼                  ▼
        ┌──────────┐    ┌──────────────┐    ┌───────────┐
        │ SQL Agent│    │  RAG Agent   │    │Email Agent│
        │          │    │              │    │           │
        │ [MCP:sql]│    │ [MCP:rag]    │    │[MCP:email]│
        └──────────┘    └──────────────┘    └───────────┘
              │                 │                  │
              └─────────────────┼──────────────────┘
                                │
                                ▼
                     ┌─────────────────────┐
                     │  Final Response     │
                     └─────────────────────┘

HOW IT WORKS:
1. User sends a message
2. Supervisor reads it and decides which agent should handle it
3. The chosen agent uses its MCP tools to complete the task
4. Result flows back to the user

LANGGRAPH CONCEPTS:
- StateGraph: the overall graph that holds all nodes/edges
- State:      a shared dict that all nodes can read/write
- Node:       a function that transforms state
- Edge:       a connection between nodes (can be conditional)
- END:        special marker meaning "we're done"
"""

import asyncio
import operator
from typing import Annotated, TypedDict, Literal

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent

from agents.agent_definitions import create_sql_agent, create_rag_agent, create_email_agent

# ---------------------------------------------------------------------------
# 1. SHARED STATE
#    Every node in the graph reads from and writes to this state.
#    `Annotated[list, operator.add]` means messages are APPENDED, not replaced.
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages:      Annotated[list[BaseMessage], operator.add]
    next_agent:    str          # which agent the supervisor chose
    agent_result:  str          # what the chosen agent returned

# ---------------------------------------------------------------------------
# 2. MCP SERVER CONFIGS
# ---------------------------------------------------------------------------
MCP_SERVERS = {
    "sql": {
        "command":   "python",
        "args":      ["mcp_servers/sql_server.py"],
        "transport": "stdio",
    },
    "email": {
        "command":   "python",
        "args":      ["mcp_servers/email_server.py"],
        "transport": "stdio",
    },
    "rag": {
        "command":   "python",
        "args":      ["mcp_servers/rag_server.py"],
        "transport": "stdio",
    },
}

# ---------------------------------------------------------------------------
# 3. SUPERVISOR NODE
#    The "brain" — reads the user's message and routes to the right agent.
# ---------------------------------------------------------------------------
SUPERVISOR_PROMPT = """You are a Supervisor Agent that routes requests to specialist agents.

Available agents:
- sql_agent:   handles database queries, inserting records, fetching customer/order data
- rag_agent:   handles knowledge base lookups, policy questions, document search
- email_agent: handles sending emails, drafting messages, listing sent emails

Analyze the user's request and respond with ONLY one of:
  sql_agent
  rag_agent
  email_agent

Nothing else. Just the agent name.
"""

async def supervisor_node(state: AgentState) -> dict:
    """
    SUPERVISOR NODE
    ---------------
    Reads the latest user message and decides which agent should handle it.
    Returns {"next_agent": "sql_agent" | "rag_agent" | "email_agent"}
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    # Get the last human message
    user_message = state["messages"][-1].content
    
    # Ask the LLM to route
    response = await llm.ainvoke([
        SystemMessage(content=SUPERVISOR_PROMPT),
        HumanMessage(content=user_message),
    ])
    
    chosen = response.content.strip().lower()
    
    # Safety fallback
    if chosen not in ("sql_agent", "rag_agent", "email_agent"):
        chosen = "rag_agent"
    
    print(f"\n🎯 Supervisor → routing to: {chosen}\n")
    return {"next_agent": chosen}


# ---------------------------------------------------------------------------
# 4. AGENT NODES (one per specialist agent)
#    Each node: opens MCP connection, loads tools, runs the agent, returns result
# ---------------------------------------------------------------------------

async def sql_agent_node(state: AgentState) -> dict:
    """
    SQL AGENT NODE
    --------------
    Connects to the SQL MCP server, loads tools, runs the agent.
    """
    print("🗄️  SQL Agent is working...")
    user_message = state["messages"][-1].content

    async with MultiServerMCPClient({"sql": MCP_SERVERS["sql"]}) as client:
        tools = client.get_tools()
        agent = create_sql_agent(tools)
        
        result = await agent.ainvoke({
            "messages": [HumanMessage(content=user_message)]
        })

    answer = result["messages"][-1].content
    return {
        "agent_result": answer,
        "messages": [AIMessage(content=f"[SQL Agent]: {answer}")]
    }


async def rag_agent_node(state: AgentState) -> dict:
    """
    RAG AGENT NODE
    --------------
    Connects to the RAG MCP server, loads tools, runs the agent.
    """
    print("📚 RAG Agent is working...")
    user_message = state["messages"][-1].content

    async with MultiServerMCPClient({"rag": MCP_SERVERS["rag"]}) as client:
        tools = client.get_tools()
        agent = create_rag_agent(tools)
        
        result = await agent.ainvoke({
            "messages": [HumanMessage(content=user_message)]
        })

    answer = result["messages"][-1].content
    return {
        "agent_result": answer,
        "messages": [AIMessage(content=f"[RAG Agent]: {answer}")]
    }


async def email_agent_node(state: AgentState) -> dict:
    """
    EMAIL AGENT NODE
    ----------------
    Connects to the Email MCP server, loads tools, runs the agent.
    """
    print("📧 Email Agent is working...")
    user_message = state["messages"][-1].content

    async with MultiServerMCPClient({"email": MCP_SERVERS["email"]}) as client:
        tools = client.get_tools()
        agent = create_email_agent(tools)
        
        result = await agent.ainvoke({
            "messages": [HumanMessage(content=user_message)]
        })

    answer = result["messages"][-1].content
    return {
        "agent_result": answer,
        "messages": [AIMessage(content=f"[Email Agent]: {answer}")]
    }


# ---------------------------------------------------------------------------
# 5. ROUTING FUNCTION (Conditional Edge)
#    LangGraph calls this after the supervisor node to decide which node is next.
# ---------------------------------------------------------------------------
def route_to_agent(state: AgentState) -> Literal["sql_agent", "rag_agent", "email_agent"]:
    """
    CONDITIONAL EDGE
    ----------------
    LangGraph uses the return value to pick the next node.
    This is how branching works in LangGraph.
    """
    return state["next_agent"]


# ---------------------------------------------------------------------------
# 6. BUILD THE GRAPH
#    Wire all nodes and edges together.
# ---------------------------------------------------------------------------
def build_supervisor_graph() -> StateGraph:
    """
    Build and compile the full multi-agent graph.
    
    Graph structure:
      START → supervisor → [route] → sql_agent / rag_agent / email_agent → END
    """
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("sql_agent",   sql_agent_node)
    graph.add_node("rag_agent",   rag_agent_node)
    graph.add_node("email_agent", email_agent_node)

    # Entry point: always start at supervisor
    graph.set_entry_point("supervisor")

    # Conditional edge: supervisor → one of the three agents
    graph.add_conditional_edges(
        "supervisor",           # from this node
        route_to_agent,         # call this function to decide
        {                       # map return value → next node
            "sql_agent":   "sql_agent",
            "rag_agent":   "rag_agent",
            "email_agent": "email_agent",
        }
    )

    # All agents end the conversation after responding
    graph.add_edge("sql_agent",   END)
    graph.add_edge("rag_agent",   END)
    graph.add_edge("email_agent", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# 7. RUN THE SYSTEM
# ---------------------------------------------------------------------------
async def run(user_query: str) -> str:
    """Run the full supervisor graph with a user query."""
    graph = build_supervisor_graph()
    
    initial_state: AgentState = {
        "messages":     [HumanMessage(content=user_query)],
        "next_agent":   "",
        "agent_result": "",
    }
    
    final_state = await graph.ainvoke(initial_state)
    return final_state["agent_result"]


# ---------------------------------------------------------------------------
# DEMO
# ---------------------------------------------------------------------------
async def demo():
    test_queries = [
        "What customers do we have in the database?",
        "What is our refund policy?",
        "Send an email to alice@example.com about her order being shipped",
    ]
    
    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"USER: {query}")
        print('='*60)
        answer = await run(query)
        print(f"ANSWER: {answer}")

if __name__ == "__main__":
    asyncio.run(demo())
