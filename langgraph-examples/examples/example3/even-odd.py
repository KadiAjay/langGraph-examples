from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables.graph import MermaidDrawMethod
import os
# os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"


class NumberState(TypedDict):
    number: int
    result: str


def check_even_odd(state: NumberState) -> str:
    if state["number"] % 2 == 0:
        return "even_node"
    else:
        return "odd_node"



def even_node(state: NumberState) -> NumberState:
    state["result"] = f"The number {state['number']} is even."
    return state



def odd_node(state: NumberState) -> NumberState:
    state["result"] = f"The number {state['number']} is odd."
    return state



workflow = StateGraph(NumberState)


workflow.add_node("even_node", even_node)
workflow.add_node("odd_node", odd_node)


workflow.add_conditional_edges(
    START,
    check_even_odd,
    {
        "even_node": "even_node",
        "odd_node": "odd_node",
    }
)


workflow.add_edge("even_node", END)
workflow.add_edge("odd_node", END)


app = workflow.compile()


# graph_image=app.get_graph().draw_mermaid_png(
#     # draw_method=MermaidDrawMethod.PYPPETEER
# )

# with open("even-odd-graph.png", "wb") as f:
#     f.write(graph_image)



result = app.invoke({"number": 5})
print(result)