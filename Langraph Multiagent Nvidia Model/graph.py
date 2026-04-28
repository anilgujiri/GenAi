import re
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from agents import (
    supervisor_llm, planner_llm, llm,
    tools, SUPERVISOR_SYSTEM, PLANNER_SYSTEM,
    search, weather, scrape, rag
)


class AgentState(TypedDict):
    input: str
    plan: str
    result: str
    next: str
    messages: List[BaseMessage]


# Map tool name strings → actual tool functions
TOOL_MAP = {
    "search": search,
    "weather": weather,
    "scrape": scrape,
    "rag": rag,
}


# ---------------------------------------------------------------
# SUPERVISOR NODE
# ---------------------------------------------------------------
def supervisor_node(state):
    messages = state.get("messages", [])
    user_msg = HumanMessage(content=state["input"])

    response = supervisor_llm.invoke([
        SystemMessage(content=SUPERVISOR_SYSTEM),
        user_msg,
    ])

    decision = response.content.strip().lower()
    next_node = "planner" if "planner" in decision else "executor"

    print(f"\nSUPERVISOR → {next_node}")

    return {
        "next": next_node,
        "messages": messages + [user_msg, AIMessage(content=decision)],
    }


# ---------------------------------------------------------------
# PLANNER NODE
# ---------------------------------------------------------------
def planner_node(state):
    response = planner_llm.invoke([
        SystemMessage(content=PLANNER_SYSTEM),
        HumanMessage(content=state["input"]),
    ])

    plan_text = response.content.strip()
    print(f"\nPLAN:\n{plan_text}")

    return {
        "plan": plan_text,
        "next": "executor",
        "messages": state["messages"],
    }


# ---------------------------------------------------------------
# PARSE + EXECUTE TOOLS DIRECTLY FROM PLAN TEXT
# e.g. '1. weather("Mumbai")' → weather.invoke("Mumbai")
# ---------------------------------------------------------------
def execute_plan(plan_text: str) -> str:
    pattern = r'(\w+)\("([^"]+)"\)'
    matches = re.findall(pattern, plan_text)

    if not matches:
        return "No tool calls found in plan."

    results = []
    for tool_name, arg in matches:
        tool_fn = TOOL_MAP.get(tool_name)
        if tool_fn is None:
            results.append(f"Unknown tool: {tool_name}")
            continue

        print(f"\nCALLING TOOL: {tool_name}({arg!r})")
        try:
            result = tool_fn.invoke(arg)
            print(f"TOOL RESULT: {result}")
            results.append(f"[{tool_name}({arg!r})]\n{result}")
        except Exception as e:
            results.append(f"[{tool_name}] Error: {e}")

    return "\n\n".join(results)


# ---------------------------------------------------------------
# EXECUTOR NODE
# ---------------------------------------------------------------
def executor_node(state):
    plan_text = state.get("plan") or ""

    # If supervisor routed directly to executor (no planner), generate plan inline
    if not plan_text:
        response = planner_llm.invoke([
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(content=state["input"]),
        ])
        plan_text = response.content.strip()
        print(f"\nINLINE PLAN:\n{plan_text}")

    # Execute tools directly — no LLM tool-calling involved
    tool_output = execute_plan(plan_text)

    # Ask LLM to summarise raw tool output into a human-friendly answer
    summary_prompt = f"""
The user asked: {state['input']}

Tool results:
{tool_output}

Summarise the above into a clear, concise answer for the user.
"""
    summary = llm.invoke(summary_prompt)
    final_answer = summary.content.strip()

    print(f"\nFINAL ANSWER:\n{final_answer}")

    return {
        "result": final_answer,
        "messages": state["messages"] + [AIMessage(content=final_answer)],
    }


# ---------------------------------------------------------------
# GRAPH DEFINITION
# ---------------------------------------------------------------
graph = StateGraph(AgentState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("planner", planner_node)
graph.add_node("executor", executor_node)

graph.set_entry_point("supervisor")

graph.add_conditional_edges(
    "supervisor",
    lambda s: "planner" if s["next"] == "planner" else "executor",
    {"planner": "planner", "executor": "executor"},
)

graph.add_edge("planner", "executor")
graph.add_edge("executor", END)

app = graph.compile()

print("\nGRAPH STRUCTURE:\n")
print(app.get_graph().draw_ascii())