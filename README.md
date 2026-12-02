# Employee Onboarding Assistant Using Multi-Agent RAG

## Project Overview

The Employee Onboarding Assistant is an AI-powered application that helps employees get answers to their onboarding-related questions using company documents.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from HR policies, IT setup guides, and onboarding requirements before generating answers.

## Features

- Answers employee onboarding questions using company documents.
- Uses RAG for document-based information retrieval.
- Uses multiple AI agents for onboarding assistance.
- Identifies conflicting or missing information.
- Escalates conflicts for human review and approval.
- Integrates n8n for workflow automation.
- Uses Gmail for sending responses and collecting approval.
- Stores onboarding request details.

## Technologies Used

- Python
- LangGraph
- CrewAI
- Ollama (Llama 3.2)
- Sentence Transformers
- Streamlit
- FastAPI
- n8n
- Gmail API
- Git and GitHub

## Project Structure

```text
Employee_Onboarding_Assistant/
│
├── a2a_server/
├── documents/
├── src/
├── app.py
├── .env.example
├── .gitignore
└── README.md
```

## How It Works

1. Employee submits an onboarding question.
2. The system retrieves relevant information from company documents.
3. AI agents process the retrieved information.
4. The system generates an onboarding response.
5. Conflicts or missing information are identified.
6. n8n automates recording and email approval.
7. Human approval is collected through Gmail.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/Manyashree123/Employee_Onboarding_Assistant.git
cd Employee_Onboarding_Assistant
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

Install the required Python packages used by the project.

### 5. Start the Ollama model

```bash
ollama run llama3.2:3b
```

### 6. Run the application

```bash
streamlit run app.py
```

## Automation

The n8n workflow receives employee details, sends the question to the backend API, records the response, and sends an email for human approval.

## GitHub Repository

https://github.com/Manyashree123/Employee_Onboarding_Assistant

## Author

Manyashree S.

Artificial Intelligence and Data Science