from fastapi import FastAPI
from src.workflow import graph

app = FastAPI(title="Employee Onboarding API")

@app.post("/onboard")
def onboard(data: dict):
    result = graph.invoke({
        "employee_name": data.get("employee_name", ""),
        "query": data.get("query", ""),
        "route": "",
        "specialist_result": "",
        "conflict_info": "",
        "final_result": ""
    })

    return {
        "employee_name": data.get("employee_name"),
        "email": data.get("email"),
        "answer": result.get("final_result", ""),
        "conflict_info": result.get("conflict_info", "")
    }