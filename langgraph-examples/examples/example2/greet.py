from typing import TypedDict
from langgraph.graph import StateGraph ,START ,END
from langchain_core.runnables.graph import MermaidDrawMethod
import os
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"



class SimpleState(TypedDict):
    message: str


def greet(state: SimpleState) -> StateGraph[SimpleState]:
    print("user said:", state["message"])
    return {
        "message": f"Hello, {state['message']}!"
    }

def finish(state: SimpleState) -> str:
    print("final response ready")
    return state["message"]


workflow = StateGraph(SimpleState)

workflow.add_node("greet", greet)
workflow.add_node("finish",finish)



workflow.add_edge(START, "greet")
workflow.add_edge("greet", "finish")
workflow.add_edge("finish", END)

app = workflow.compile()

graph_image=app.get_graph().draw_mermaid_png(
    # draw_method=MermaidDrawMethod.PYPPETEER
)

with open("graph.png", "wb") as f:
    f.write(graph_image)


result=app.invoke({
    "message": "hi there"
})

print("final result:",result)
