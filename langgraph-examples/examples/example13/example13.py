from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv
from pydantic import BaseModel

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOpenAI(model="gpt-4o-mini")

# Fix for Mermaid rendering
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"

# 1. State (Graph State)
class GraphState(TypedDict):
    query: str
    answer: str
    is_good: bool
    feedback: str
    attempts: int


# 2. Structured Output Model
class EvalOutput(BaseModel):
    is_good: bool
    feedback: str


eval_llm = llm.with_structured_output(EvalOutput)

# 3. Nodes

def generate_node(state: GraphState) -> GraphState:
    """Generate answer"""
    print("Generating answer...")

    response = llm.invoke(state["query"])
    answer = response.content

    return {
        **state,
        "answer": answer,
        "attempts": state["attempts"] + 1
    }


def evaluate_node(state: GraphState) -> GraphState:
    """Evaluate answer quality using LLM"""
    print("Evaluating answer...")

    prompt = f"""
Question: {state['query']}
Answer: {state['answer']}

Evaluate the answer quality.

Return:
- is_good: true if complete and correct, otherwise false
- feedback: what is missing or incorrect
"""

    result = eval_llm.invoke(prompt)

    print(f"Evaluation → is_good={result.is_good}, feedback={result.feedback}")

    return {
        **state,
        "is_good": result.is_good,
        "feedback": result.feedback
    }


def route(state: GraphState) -> str:
    """Routing logic"""
    if state["is_good"] or state["attempts"] >= 3:
        return "end"
    return "retry"


# 4. Build Graph
workflow = StateGraph(GraphState)

workflow.add_node("generate", generate_node)
workflow.add_node("evaluate", evaluate_node)

workflow.add_edge(START, "generate")
workflow.add_edge("generate", "evaluate")

workflow.add_conditional_edges(
    "evaluate",
    route,
    {
        "retry": "generate",
        "end": END
    }
)


app = workflow.compile()


graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
)

with open("eval_workflow.png", "wb") as f:
    f.write(graph_image)


result = app.invoke({
    "query": "Explain Quantum Physics in detail",
    "answer": "",
    "is_good": False,
    "feedback": "",
    "attempts": 0
})

# 7. Output
print("\nFinal Answer:\n", result["answer"])
print("\nAttempts:", result["attempts"])
print("\nFeedback:", result["feedback"])