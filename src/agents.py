
from crewai import Agent, Task, Crew, LLM
from src.rag import build_index, retrieve

# Load the onboarding documents
chunks, embeddings = build_index()

# Local LLM
llm = LLM(
    model="ollama/llama3.2:3b",
    base_url="http://localhost:11434"
)


def get_hr_context(query):
    results = retrieve(query, chunks, embeddings, top_k=3)

    context = "\n\n".join(
        [
            f"Source: {r['source']} | Section: {r['section']}\n{r['text']}"
            for r in results
        ]
    )
    return context


def create_onboarding_crew(employee_name, query):

    context = get_hr_context(query)

    # Agent 1: HR Specialist
    hr_agent = Agent(
        role="HR Onboarding Specialist",
        goal="Provide accurate HR onboarding guidance using policy evidence.",
        backstory=(
            "You are an HR specialist at BrightPath Technologies. "
            "You carefully verify policies and never invent information."
        ),
        llm=llm,
        verbose=True
    )

    # Agent 2: Onboarding Coordinator
    coordinator = Agent(
        role="Employee Onboarding Coordinator",
        goal="Create a clear onboarding plan for new employees.",
        backstory=(
            "You coordinate employee onboarding and combine verified "
            "information from HR and IT."
        ),
        llm=llm,
        verbose=True
    )

    # HR Task
    hr_task = Task(
        description=f"""
        Employee: {employee_name}

        Answer this onboarding question:
        {query}

        Use ONLY this document evidence:
        {context}

        Mention the source document and section.
        Identify any missing or conflicting information.
        """,
        expected_output=(
            "An evidence-based HR response with source references "
            "and any identified conflicts."
        ),
        agent=hr_agent
    )

    # Coordinator Task
    coordination_task = Task(
        description=f"""
        Prepare a simple onboarding response for {employee_name}.

        Use the HR specialist's findings from the previous task.
        Organize the information into clear action items.
        Identify unresolved questions that require human clarification.
        Do not invent policies.
        """,
        expected_output=(
            "A clear employee onboarding plan with action items "
            "and unresolved issues."
        ),
        agent=coordinator,
        context=[hr_task]
    )

    crew = Crew(
        agents=[hr_agent, coordinator],
        tasks=[hr_task, coordination_task],
        verbose=True
    )

    return crew.kickoff()


if __name__ == "__main__":
    result = create_onboarding_crew(
        "Test Employee",
        "What documents must I submit before joining?"
    )

    print("\n===== ONBOARDING RESULT =====\n")
    print(result)
