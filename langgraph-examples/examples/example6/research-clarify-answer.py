
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"

load_dotenv()

llm = ChatOpenAI(model="gpt-4", temperature=0)

#1. Define shared state
class AgentState(TypedDict):
   query: str
   decision: str
   response: str

#2. Nodes
def classify_node(state: AgentState) -> AgentState:
   """
   LLM decides if the query is clear or needs clarification.
   """
   query = state["query"]

   prompt = f"""
    Classify the user query as:
   - clear
   - unclear
    Query: {query}

    Respond with only one word: "clear" or "unclear".
    """
   decision = llm.invoke(prompt).content.strip().lower()

   print(f"LLM Decision: {decision}")

   return {
        **state,
        "decision": decision,
    }

def answer_node(state: AgentState) -> AgentState:
   prompt = f"""    Answer the following query clearly and completely:
    Query: {state['query']}

    Respond with a clear and complete answer.
    """
   answer = llm.invoke(prompt)

   return {
       **state,
       "response": f"Answering clearly: {state['query']}\n{answer.content.strip()}"
   }


def clarify_node(state: AgentState) -> AgentState:
   return {
       **state,
       "response": f"Requesting clarification: {state['query']} -> [The query is unclear. Please provide more details.]"
   }


#3. Router
def route(state: AgentState) -> str:
   return state["decision"]

#4. Build the graph
workflow = StateGraph(AgentState)
workflow.add_node("classify", classify_node)
workflow.add_node("answer", answer_node)
workflow.add_node("clarify", clarify_node)

workflow.add_edge(START, "classify")

workflow.add_conditional_edges(
    "classify",
    route,
    {
        "clear": "answer",
        "unclear": "clarify"
    }

)


workflow.add_edge("answer", END)
workflow.add_edge("clarify", END)

app = workflow.compile()

#5. Run the graph
graph_image = app.get_graph().draw_mermaid_png(
   draw_method=MermaidDrawMethod.PYPPETEER
)
with open("basic-flow-graph.png", "wb") as f:
    f.write(graph_image)



initial_state={
   "query": "What is the capital of France?",}

result=app.invoke(initial_state)
print("Final Result:", result["response"])



