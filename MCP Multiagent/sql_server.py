"""
MCP Server: SQL Tools
=====================
This is a standalone MCP server that exposes SQL tools.
The SQL Agent connects to this server to get its tools.

Think of MCP servers like a plugin store —
the agent "downloads" tools from here at runtime.
"""

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
import sqlite3
import json
import asyncio

# ---------------------------------------------------------------------------
# Database setup — a simple in-memory SQLite DB for demo
# ---------------------------------------------------------------------------
DB_PATH = "demo.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            plan TEXT DEFAULT 'free'
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id INTEGER,
            product TEXT,
            amount REAL,
            status TEXT DEFAULT 'pending'
        )
    """)
    # Seed data
    cursor.execute("SELECT COUNT(*) FROM customers")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            "INSERT INTO customers (name, email, plan) VALUES (?, ?, ?)",
            [
                ("Alice Johnson", "alice@example.com", "premium"),
                ("Bob Smith",    "bob@example.com",   "free"),
                ("Carol White",  "carol@example.com", "premium"),
            ]
        )
        cursor.executemany(
            "INSERT INTO orders (customer_id, product, amount, status) VALUES (?, ?, ?, ?)",
            [
                (1, "Widget Pro",  99.99, "completed"),
                (2, "Widget Lite", 29.99, "pending"),
                (3, "Widget Pro",  99.99, "completed"),
            ]
        )
    conn.commit()
    conn.close()

# ---------------------------------------------------------------------------
# MCP Server definition
# ---------------------------------------------------------------------------
app = Server("sql-tools-server")

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """Advertise available tools to any agent that connects."""
    return [
        types.Tool(
            name="sql_select",
            description="Run a SELECT query against the database and return rows as JSON.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A valid SQL SELECT statement"
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="sql_insert",
            description="Insert a new row into a table.",
            inputSchema={
                "type": "object",
                "properties": {
                    "table":  {"type": "string", "description": "Table name"},
                    "values": {"type": "object", "description": "Column→value mapping"}
                },
                "required": ["table", "values"]
            }
        ),
        types.Tool(
            name="sql_list_tables",
            description="List all tables in the database.",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    """Execute the requested tool and return the result."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # rows behave like dicts
    cursor = conn.cursor()

    try:
        if name == "sql_list_tables":
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row["name"] for row in cursor.fetchall()]
            result = {"tables": tables}

        elif name == "sql_select":
            query = arguments["query"]
            # Basic safety guard
            if not query.strip().upper().startswith("SELECT"):
                raise ValueError("Only SELECT queries are allowed via sql_select.")
            cursor.execute(query)
            rows = [dict(r) for r in cursor.fetchall()]
            result = {"rows": rows, "count": len(rows)}

        elif name == "sql_insert":
            table  = arguments["table"]
            values = arguments["values"]
            cols   = ", ".join(values.keys())
            placeholders = ", ".join(["?"] * len(values))
            cursor.execute(
                f"INSERT INTO {table} ({cols}) VALUES ({placeholders})",
                list(values.values())
            )
            conn.commit()
            result = {"inserted_id": cursor.lastrowid, "status": "success"}

        else:
            result = {"error": f"Unknown tool: {name}"}

    except Exception as e:
        result = {"error": str(e)}
    finally:
        conn.close()

    return [types.TextContent(type="text", text=json.dumps(result, indent=2))]


async def main():
    init_db()
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
