"""
MCP Server: Email Tools
=======================
Exposes email-related tools (send, draft, list inbox).
In production you'd wire this to Gmail / SendGrid / SES.
For this demo we just log to a local JSON file.
"""

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types
import json, asyncio, datetime, pathlib

OUTBOX_FILE = pathlib.Path("email_outbox.json")
app = Server("email-tools-server")

def _load_outbox() -> list:
    if OUTBOX_FILE.exists():
        return json.loads(OUTBOX_FILE.read_text())
    return []

def _save_outbox(data: list):
    OUTBOX_FILE.write_text(json.dumps(data, indent=2))

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="send_email",
            description="Send an email to a recipient.",
            inputSchema={
                "type": "object",
                "properties": {
                    "to":      {"type": "string", "description": "Recipient email address"},
                    "subject": {"type": "string", "description": "Email subject line"},
                    "body":    {"type": "string", "description": "Email body text"},
                },
                "required": ["to", "subject", "body"]
            }
        ),
        types.Tool(
            name="draft_email",
            description="Draft an email without sending it.",
            inputSchema={
                "type": "object",
                "properties": {
                    "to":      {"type": "string"},
                    "subject": {"type": "string"},
                    "body":    {"type": "string"},
                },
                "required": ["to", "subject", "body"]
            }
        ),
        types.Tool(
            name="list_sent_emails",
            description="List all emails that have been sent.",
            inputSchema={"type": "object", "properties": {}}
        ),
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    outbox = _load_outbox()

    if name == "send_email":
        record = {
            "id":        len(outbox) + 1,
            "status":    "sent",
            "to":        arguments["to"],
            "subject":   arguments["subject"],
            "body":      arguments["body"],
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }
        outbox.append(record)
        _save_outbox(outbox)
        result = {"status": "sent", "message_id": record["id"]}

    elif name == "draft_email":
        record = {
            "id":        len(outbox) + 1,
            "status":    "draft",
            "to":        arguments["to"],
            "subject":   arguments["subject"],
            "body":      arguments["body"],
            "timestamp": datetime.datetime.utcnow().isoformat(),
        }
        outbox.append(record)
        _save_outbox(outbox)
        result = {"status": "draft_saved", "draft_id": record["id"]}

    elif name == "list_sent_emails":
        sent = [e for e in outbox if e["status"] == "sent"]
        result = {"emails": sent, "count": len(sent)}

    else:
        result = {"error": f"Unknown tool: {name}"}

    return [types.TextContent(type="text", text=json.dumps(result, indent=2))]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())

if __name__ == "__main__":
    asyncio.run(main())
