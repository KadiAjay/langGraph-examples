from typing import TypedDict, List
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"


llm = ChatOpenAI(model="gpt-4", temperature=0)

LONG_TERM_MEMORY =[]

class MemoryState(TypedDict):
    query:str
    memory:List[str]
    response:str



def retreive_memory(state:MemoryState):
    """fetch stored user preferences"""

    print("retreving memory..")

    return {
        **state,
        "memory":LONG_TERM_MEMORY
    }


def generate_response(state: MemoryState):
    """Generate answer using memory"""

    print("generating response...")

    memory_text = "\n".join(state["memory"])

    prompt = f"""
    user preference
    {memory_text}
        answer the question accordingly 
        question : {state['query']}
    """


    answer=llm.invoke(prompt).content

    return {
        **state,
        "response":answer
    }


def store_memory(state:MemoryState):
    """ Store useful long term info """
    print("checking if we should store memory..")

    query = state["query"]

    
    prompt = f"""
    Analyze the following user query and extract any user preference or requirement mentioned.
    Return ONLY a single sentence describing the preference. If no clear preference is mentioned,
    return 'No preference detected'.
    
    Query: {query}
    """

    preference = llm.invoke(prompt).content
    
    if preference and preference != "No preference detected":
        LONG_TERM_MEMORY.append(preference)
        print(f"Stored preference: {preference}")

    return {
        **state,
        "memory": LONG_TERM_MEMORY
    }



workflow = StateGraph(MemoryState)

workflow.add_node("retrive_memory", retreive_memory)
workflow.add_node("generate_response", generate_response)
workflow.add_node("store_memory", store_memory)

workflow.add_edge(START, "retrive_memory")
workflow.add_edge("retrive_memory", "generate_response")
workflow.add_edge("generate_response", "store_memory")
workflow.add_edge("store_memory", END)


app=workflow.compile()

graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
    )
with open("llm.png", "wb") as f:    
    f.write(graph_image) 


while True:
    user_input =input("you: ").strip()

    if not user_input:
        continue

    if user_input.lower() in ("quit","exit"):

        print("goodbyee")
        break
    result=app.invoke({
        "query":user_input,
        "memory":[],
        "response":""

    })


    print(result["response"])
    print(f"[Memory :{LONG_TERM_MEMORY}]\n")
    

