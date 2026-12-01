
from src.conflict import detect_conflicts
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from ollama import chat
import requests

from src.rag import build_index, retrieve

# Load RAG documents
chunks, embeddings = build_index()


# Shared State
class OnboardingState(TypedDict):
    employee_name: str
    query: str
    route: str
    specialist_result: str
    conflict_info: str
    final_result: str


# Router
def router(state: OnboardingState):
    query = state["query"].lower()

    it_keywords = [
        "laptop", "software", "wifi", "wi-fi",
        "password", "technical", "access",
        "computer", "git", "installation"
    ]

    if any(word in query for word in it_keywords):
        return "it_specialist"

    return "hr_specialist"


# HR Specialist Node
def hr_specialist(state: OnboardingState):

    results = retrieve(
        state["query"],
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

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an HR specialist. Answer only using "
                    "the supplied evidence. Mention sources. "
                    "Flag missing or conflicting information."
                )
            },
            {
                "role": "user",
                "content": f"Question: {state['query']}\n\nEvidence:\n{context}"
            }
        ]
    )

    return {
        "specialist_result": response.message.content
    }


# IT Specialist Node (A2A call)
def it_specialist(state: OnboardingState):

    response = requests.post(
        "http://127.0.0.1:8001/it-help",
        json={
            "employee_name": state["employee_name"],
            "query": state["query"]
        },
        timeout=120
    )

    response.raise_for_status()
    data = response.json()

    return {
        "specialist_result": (
            data["answer"] + "\nSources: " + str(data["sources"])
        )
    }

# Conflict Detection Node
def conflict_check(state: OnboardingState):

    result = detect_conflicts()

    return {
        "conflict_info": str(result)
    }


# Coordinator Node
def coordinator(state: OnboardingState):

    response = chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an employee onboarding coordinator. "
                    "Organize the specialist's evidence into a clear "
                    "employee response. Do not invent policies. "
                    "Flag unresolved conflicts for human review."
                )
            },
            {
                "role": "user",
                "content": (
    f"Employee: {state['employee_name']}\n"
    f"Question: {state['query']}\n\n"
    f"Specialist findings:\n{state['specialist_result']}\n\n"
    f"Conflict findings:\n{state['conflict_info']}\n\n"
    "If a conflict is detected, clearly flag it for human "
    "clarification. Do not resolve it by guessing."
)
            }
        ]
    )

    return {
        "final_result": response.message.content
    }


# Build LangGraph
# Build LangGraph
graph_builder = StateGraph(OnboardingState)

graph_builder.add_node("hr_specialist", hr_specialist)
graph_builder.add_node("it_specialist", it_specialist)
graph_builder.add_node("conflict_check", conflict_check)
graph_builder.add_node("coordinator", coordinator)

graph_builder.add_conditional_edges(
    START,
    router,
    {
        "hr_specialist": "hr_specialist",
        "it_specialist": "it_specialist"
    }
)

graph_builder.add_edge("hr_specialist", "conflict_check")
graph_builder.add_edge("it_specialist", "conflict_check")
graph_builder.add_edge("conflict_check", "coordinator")
graph_builder.add_edge("coordinator", END)

graph = graph_builder.compile()


# Test
if __name__ == "__main__":

    result = graph.invoke({
        "employee_name": "Test Employee",
        "query": "What documents must I submit before joining?",
        "route": "",
        "specialist_result": "",
        "conflict_info": "",
        "final_result": ""
    })

    print("\n===== LANGGRAPH RESULT =====\n")
    print(result["final_result"])
