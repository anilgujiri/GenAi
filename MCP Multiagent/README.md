# 🤖 Multi-Agent System — LangGraph + MCP

A **Supervisor Agent** that routes requests to specialist agents, each with their own tools delivered via **MCP (Model Context Protocol)**.

---

## 📁 Project Structure

```
multi_agent_system/
├── main.py                        # CLI entry point
├── supervisor_graph.py            # Main LangGraph orchestration
├── requirements.txt
│
├── agents/
│   └── agent_definitions.py      # SQL, RAG, Email agent builders
│
├── tools/
│   └── mcp_tool_loader.py        # MCP ↔ LangChain bridge
│
└── mcp_servers/
    ├── sql_server.py              # MCP server: SQL tools
    ├── email_server.py            # MCP server: Email tools
    └── rag_server.py              # MCP server: RAG/search tools
```

---

## 🧠 Core Concepts (Simple Terms)

### What is an Agent?
An agent = **LLM + Tools + a goal**.  
The LLM decides *which tool to use*, calls it, reads the result, and loops until done.

### What is LangGraph?
LangGraph is like a **flowchart engine** for AI.  
You define *nodes* (workers) and *edges* (connections), and it manages the flow of data between them.

### What is MCP (Model Context Protocol)?
MCP is like a **USB standard for AI tools**.  
Instead of hardcoding tools inside each agent, you run a separate MCP server that *exports* tools.  
Agents connect and download whatever tools they need — swappable, reusable, language-agnostic.

### What is RAG?
RAG = **Retrieve, then Generate**.  
Instead of the LLM guessing from memory, it first *fetches* relevant documents, then answers based on those facts.

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│   SUPERVISOR NODE   │  ← LLM reads query, picks the right agent
│  (gpt-4o-mini)      │
└──────────┬──────────┘
           │ conditional edge (routes based on query type)
     ┌─────┴──────────────┐
     │                    │
     ▼                    ▼                    ▼
┌──────────┐       ┌──────────────┐     ┌───────────────┐
│SQL Agent │       │  RAG Agent   │     │  Email Agent  │
│          │       │              │     │               │
│ connects │       │  connects    │     │  connects     │
│ to MCP ↓ │       │  to MCP ↓    │     │  to MCP ↓     │
├──────────┤       ├──────────────┤     ├───────────────┤
│sql_select│       │retrieve_docs │     │send_email     │
│sql_insert│       │add_document  │     │draft_email    │
│list_table│       │list_documents│     │list_sent      │
└──────────┘       └──────────────┘     └───────────────┘
     │                    │                    │
     └────────────────────┼────────────────────┘
                          ▼
                   Final Answer → User
```

---

## 🔄 Step-by-Step Flow

### Step 1 — User sends a query
```
"What customers do we have in the database?"
```

### Step 2 — Supervisor decides routing
The Supervisor LLM sees available agents and picks:
```
→ sql_agent
```

### Step 3 — SQL Agent connects to MCP server
The SQL Agent spawns the `sql_server.py` MCP server as a subprocess and loads its tools:
- `sql_select`
- `sql_insert`  
- `sql_list_tables`

### Step 4 — SQL Agent uses tools (ReAct loop)
```
Thought: I need to query the customers table
Action:  sql_select("SELECT * FROM customers")
Result:  [{"id":1,"name":"Alice",...}, ...]
Answer:  "We have 3 customers: Alice, Bob, Carol."
```

### Step 5 — Answer returns to user
The result propagates back through the graph state to the user.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set your OpenAI API key
```bash
export OPENAI_API_KEY="sk-your-key-here"
```

### 3. Run the system
```bash
python main.py
```

### 4. Try example queries

**SQL queries:**
- `"Show me all customers"`
- `"Insert a new customer named Dave with email dave@test.com"`
- `"What orders are pending?"`

**RAG queries:**
- `"What is the refund policy?"`
- `"How long does shipping take?"`
- `"What are premium plan benefits?"`

**Email queries:**
- `"Send an email to alice@example.com saying her order shipped"`
- `"Draft a welcome email to bob@example.com"`
- `"Show me all sent emails"`

---

## 🔌 How MCP Connection Works

Each MCP server is a **separate Python process**:

```python
# This is what happens when an agent needs its tools:

async with MultiServerMCPClient({
    "sql": {
        "command":   "python",
        "args":      ["mcp_servers/sql_server.py"],
        "transport": "stdio",   # communicate via stdin/stdout
    }
}) as client:
    tools = client.get_tools()  # fetch tool definitions from MCP server
    agent = create_react_agent(llm, tools)
    result = await agent.ainvoke({"messages": [...]})
```

The MCP server runs, the agent calls tools over stdio, then the process exits.  
This means tools are **isolated** — a bug in the SQL server can't crash the email server.

---

## 🔧 Adding a New Agent

1. **Create the MCP server** in `mcp_servers/new_server.py`
2. **Add it to** `MCP_SERVERS` dict in `supervisor_graph.py`
3. **Create the agent** in `agents/agent_definitions.py`
4. **Add the node** to the graph in `supervisor_graph.py`
5. **Update the supervisor prompt** to mention the new agent
6. **Add routing** in `route_to_agent()`

That's it! The supervisor will automatically route relevant queries to it.

---

## 📦 Key Libraries

| Library | Role |
|---------|------|
| `langgraph` | Graph engine — manages agent flow and state |
| `langchain-openai` | LLM interface (swap for any LLM) |
| `mcp` | MCP protocol — tool server/client |
| `langchain-mcp-adapters` | Converts MCP tools → LangChain tools |
| `faiss-cpu` | Vector store for RAG (swap for Pinecone etc.) |
