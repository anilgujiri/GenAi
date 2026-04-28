def summarize_document(llm, text):

    prompt = f"""
Summarize the document clearly within 500 words.

Document:
{text}

Summary:
"""

    response = llm.invoke(prompt)

    return response.content