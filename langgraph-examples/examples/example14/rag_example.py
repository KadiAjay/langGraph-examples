from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv

load_dotenv()
llm = ChatOpenAI(model="gpt-4", temperature=0)
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"


LONG_TERM_MEMORY=["User prefer simple explanations"]

Documents = {
    "solar system": "the solar system is a gravitationally bound system of the sun and the ...",
    "rag": "RAG combines retreival with genration using external knowledge"
}

class AgentState(TypedDict):
    query:str
    memory:List[str]
    context:str
    answer:str
    is_good:bool
    attempts:int



def retrieve_memory(state:AgentState):
    return {
        
        "memory":LONG_TERM_MEMORY
    }


def retrieve_docs(state:AgentState):
    query=state["query"].lower()
    context=""


    for key,value in Documents.items():
        if key in query:
            context+=value+"\n"
    if not context:
        context="no relevent documents"


    return{
        "context":context
    }


def generate_node(state):
    print("generating answer...")

    memory_text="\n".join(state["memory"])

    prompt=f"""
    user preferences: 
    {memory_text}

    context :
    {state['context']}

    question:
    {state['query']}

    answer clearly.
    """


    answer=llm.invoke(prompt).content

    return {
        "answer":answer,
        "attempts": state["attempts"] + 1
    }


def evaluate_node(state: AgentState) -> AgentState:
   print("🧪 Evaluating answer...")


   prompt = f"""
   Question: {state['query']}
   Context: {state['context']}
   Answer: {state['answer']}


   Is the answer correct and complete based on the context?


   Respond with only: yes or no
   """


   result = llm.invoke(prompt).content.strip().lower()


   return {
       **state,
       "is_good": result == "yes"
   }




# 3. Router


def route(state: AgentState) -> str:
   if state["is_good"] or state["attempts"] >= 3:
       return "end"
   return "retry"




# 4. Build graph


workflow = StateGraph(AgentState)


workflow.add_node("memory", retrieve_memory)
workflow.add_node("retrieve", retrieve_docs)
workflow.add_node("generate", generate_node)
workflow.add_node("evaluate", evaluate_node)


workflow.add_edge(START, "memory")
workflow.add_edge("memory", "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", "evaluate")


workflow.add_conditional_edges(
   "evaluate",
   route,
   {
       "retry": "generate",
       "end": END
   }
)




# 5. Compile
app = workflow.compile()
# Generate and save the graph visualization
graph_image = app.get_graph().draw_mermaid_png(
   draw_method=MermaidDrawMethod.PYPPETEER
)
with open("examples/example14/rag_workflow.png", "wb") as f:
   f.write(graph_image)




# 6. Run


result = app.invoke({
   "query": "What is Solar System?",
   "memory": [],
   "context": "",
   "answer": "",
   "is_good": False,
   "attempts": 0
})


print("\nFinal Answer:", result["answer"])
print("Attempts:", result["attempts"])
