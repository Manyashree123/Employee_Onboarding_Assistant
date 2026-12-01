
from fastapi import FastAPI
from pydantic import BaseModel
from ollama import chat

from src.rag import build_index, retrieve

app = FastAPI(title="IT Specialist Agent")

# Load RAG knowledge base
chunks, embeddings = build_index()


class ITRequest(BaseModel):
    employee_name: str
    query: str


@app.post("/it-help")
def it_help(request: ITRequest):

    # Retrieve relevant information
    results = retrieve(
        request.query,
        chunks,
        embeddings,
        top_k=3
    )

    context = "\n\n".join(
        [
            f"Source: {r['source']} | Section: {r['section']}\n{r['text']}"
            for r in results
        ]
    )

    # Ask the local LLM using retrieved evidence
    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are the IT onboarding specialist at BrightPath Technologies. "
                    "Answer only using the supplied document context. "
                    "If the context does not contain the answer, state that "
                    "the information is unavailable and needs human clarification. "
                    "Do not invent policies."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Employee: {request.employee_name}\n"
                    f"Question: {request.query}\n\n"
                    f"Document context:\n{context}"
                )
            }
        ]
    )

    return {
        "agent": "IT Specialist",
        "employee": request.employee_name,
        "answer": response.message.content,
        "sources": [
            {
                "source": r["source"],
                "section": r["section"]
            }
            for r in results
        ]
    }
