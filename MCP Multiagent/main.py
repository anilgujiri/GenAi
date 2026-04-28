"""
main.py — Entry point for the Multi-Agent System
=================================================
Run with:  python main.py
"""

import asyncio
import os
from supervisor_graph import run

# Set your OpenAI key or load from .env
# os.environ["OPENAI_API_KEY"] = "sk-..."

BANNER = """
╔══════════════════════════════════════════════════════╗
║         MULTI-AGENT SYSTEM  (LangGraph + MCP)       ║
╠══════════════════════════════════════════════════════╣
║  Supervisor routes your query to the right agent:   ║
║    🗄️  SQL Agent   — database queries & inserts      ║
║    📚  RAG Agent   — knowledge base search           ║
║    📧  Email Agent — send & draft emails             ║
╚══════════════════════════════════════════════════════╝

Type 'quit' or 'exit' to stop.
"""

async def main():
    print(BANNER)
    
    while True:
        try:
            user_input = input("\n💬 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        print("\n⏳ Processing...\n")
        try:
            answer = await run(user_input)
            print(f"\n✅ Response:\n{answer}")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Make sure your OPENAI_API_KEY is set in the environment.")


if __name__ == "__main__":
    asyncio.run(main())
