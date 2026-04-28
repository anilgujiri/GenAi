import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    model="meta/llama3-70b-instruct",
    openai_api_key=os.getenv("NVIDIA_API_KEY"),
    openai_api_base=os.getenv("NVIDIA_BASE_URL"),
)

response = llm.invoke("Explain LangGraph in simple terms")

print(response.content)