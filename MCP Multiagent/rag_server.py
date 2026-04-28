"""
MCP Server: RAG Tools
=====================
Exposes document retrieval tools backed by a simple
in-memory vector store (FAISS).  In production you'd
swap FAISS for Pinecone / Weaviate / pgvector etc.
"""

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
import json, asyncio

app = Server("rag-tools-server")

# ---------------------------------------------------------------------------
# Tiny in-memory "vector store" — just keyword matching for zero-dependency demo
# Replace with real FAISS + embeddings in production
# ---------------------------------------------------------------------------
DOCUMENTS = [
    {
        "id": "doc1",
        "title": "Refund Policy",
        "content": "Customers can request a full refund within 30 days of purchase. "
                   "Premium plan customers get a 60-day refund window. "
                   "Refunds are processed within 5-7 business days."
    },
    {
        "id": "doc2",
        "title": "Shipping Information",
        "content": "Standard shipping takes 5-7 business days. "
                   "Express shipping takes 1-2 business days and costs $15. "
                   "Free shipping is available for orders over $50."
    },
    {
        "id": "doc3",
        "title": "Premium Plan Benefits",
        "content": "Premium plan includes priority support, 60-day refunds, "
                   "unlimited API calls, and a dedicated account manager. "
                   "Premium costs $99/month or $990/year."
    },
    {
        "id": "doc4",
        "title": "Privacy Policy",
        "content": "We collect only necessary data. We never sell user data to third parties. "
                   "Users can request data deletion at any time via support@example.com."
    },
]

def _keyword_search(query: str, top_k: int = 2) -> list[dict]:
    """Simple keyword overlap scoring (replace with embeddings in prod)."""
    query_words = set(query.lower().split())
    scored = []
    for doc in DOCUMENTS:
        text_words = set((doc["title"] + " " + doc["content"]).lower().split())
        score = len(query_words & text_words)
        scored.append((score, doc))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in scored[:top_k] if _ > 0]


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="retrieve_documents",
            description="Search the knowledge base and return the most relevant document chunks.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query / question to look up."
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "How many documents to return (default 2).",
                        "default": 2
                    }
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="add_document",
            description="Add a new document to the knowledge base.",
            inputSchema={
                "type": "object",
                "properties": {
                    "title":   {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["title", "content"]
            }
        ),
        types.Tool(
            name="list_documents",
            description="List all document titles in the knowledge base.",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "retrieve_documents":
        query = arguments["query"]
        top_k = arguments.get("top_k", 2)
        docs  = _keyword_search(query, top_k)
        result = {
            "query": query,
            "results": docs,
            "count": len(docs)
        }

    elif name == "add_document":
        new_doc = {
            "id":      f"doc{len(DOCUMENTS)+1}",
            "title":   arguments["title"],
            "content": arguments["content"],
        }
        DOCUMENTS.append(new_doc)
        result = {"status": "added", "id": new_doc["id"]}

    elif name == "list_documents":
        result = {"documents": [{"id": d["id"], "title": d["title"]} for d in DOCUMENTS]}

    else:
        result = {"error": f"Unknown tool: {name}"}

    return [types.TextContent(type="text", text=json.dumps(result, indent=2))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
