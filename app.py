
import streamlit as st
from src.workflow import graph

st.set_page_config(
    page_title="Employee Onboarding Assistant",
    page_icon="🏢",
    layout="centered"
)

st.title("🏢 Employee Onboarding Assistant")
st.caption("Multi-Agent RAG System | BrightPath Technologies")

st.divider()

employee_name = st.text_input("Employee Name", placeholder="Enter employee name")

query = st.text_area(
    "Your onboarding question",
    placeholder="Ask about HR policies, documents, software, laptop, access..."
)

if st.button("Generate Onboarding Response", type="primary"):

    if not employee_name.strip() or not query.strip():
        st.warning("Please enter both employee name and question.")

    else:
        with st.spinner("Agents are working... Please wait."):

            try:
                result = graph.invoke({
                    "employee_name": employee_name,
                    "query": query,
                    "route": "",
                    "specialist_result": "",
                    "conflict_info": "",
                    "final_result": ""
                })

                st.success("Response generated!")

                st.subheader("Onboarding Response")
                st.write(result["final_result"])

                if result.get("conflict_info"):
                    st.subheader("Conflict Review")
                    st.write(result["conflict_info"])

            except Exception as e:
                st.error(f"An error occurred: {e}")

st.divider()

st.caption("Powered by Python, LangGraph, CrewAI, RAG and Ollama")
