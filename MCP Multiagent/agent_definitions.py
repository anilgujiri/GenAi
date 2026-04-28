"""
agents/agent_definitions.py
============================
Each agent is built using LangGraph's `create_react_agent`.
An agent = LLM + Tools + a system prompt that defines its role.

Think of agents like specialists:
  - SQL Agent   → the database expert
  - RAG Agent   → the document/knowledge expert
  - Email Agent → the communications expert
"""

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage


# ---------------------------------------------------------------------------
# Shared LLM — all agents use the same model (you can give different models)
# ---------------------------------------------------------------------------
def get_llm(model: str = "gpt-4o-mini", temperature: float = 0) -> ChatOpenAI:
    return ChatOpenAI(model=model, temperature=temperature)


# ---------------------------------------------------------------------------
# SQL Agent
# ---------------------------------------------------------------------------
SQL_AGENT_PROMPT = """You are a SQL Database Agent. Your job is to:
- Query the database to retrieve information
- Insert new records when asked
- List available tables

Always use the tools provided. Return results in a clear, structured way.
Never guess — always query the database for accurate data.
"""

def create_sql_agent(tools: list):
    """
    Create the SQL Agent with its MCP-loaded tools.
    
    tools: list of LangChain tools from the SQL MCP server
           e.g. [sql_select, sql_insert, sql_list_tables]
    """
    llm = get_llm()
    return create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=SystemMessage(content=SQL_AGENT_PROMPT),
    )


# ---------------------------------------------------------------------------
# RAG Agent
# ---------------------------------------------------------------------------
RAG_AGENT_PROMPT = """You are a RAG (Retrieval-Augmented Generation) Agent. Your job is to:
- Search the knowledge base for relevant documents
- Answer questions using only the retrieved information
- Add new documents to the knowledge base when needed

Always retrieve documents first before answering.
If no relevant documents are found, say so honestly.
"""

def create_rag_agent(tools: list):
    """
    Create the RAG Agent with its MCP-loaded tools.
    
    tools: list of LangChain tools from the RAG MCP server
           e.g. [retrieve_documents, add_document, list_documents]
    """
    llm = get_llm()
    return create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=SystemMessage(content=RAG_AGENT_PROMPT),
    )


# ---------------------------------------------------------------------------
# Email Agent
# ---------------------------------------------------------------------------
EMAIL_AGENT_PROMPT = """You are an Email Agent. Your job is to:
- Send emails to customers or team members
- Draft emails for review
- List sent emails

Always confirm the recipient, subject, and body before sending.
Write professional, clear, and concise emails.
"""

def create_email_agent(tools: list):
    """
    Create the Email Agent with its MCP-loaded tools.
    
    tools: list of LangChain tools from the Email MCP server
           e.g. [send_email, draft_email, list_sent_emails]
    """
    llm = get_llm()
    return create_react_agent(
        model=llm,
        tools=tools,
        state_modifier=SystemMessage(content=EMAIL_AGENT_PROMPT),
    )
