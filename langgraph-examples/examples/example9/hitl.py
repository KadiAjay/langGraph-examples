from typing import TypedDict,List, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

import os
from dotenv import load_dotenv
load_dotenv()

os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"

llm = ChatOpenAI(model="gpt-4", temperature=0)



class AgentState(TypedDict):
    query:str
    draft_answer:str
    feedback:List[str]
    approved:bool 
    final_answer:str




def draft_node(state:AgentState):
    """llm draft an answer
    """
    prompt= f"""
    you are an agent .draft an answer for the query:
    Query: {state['query']}
    
    """
    

    response =llm.invoke(prompt).content.strip()


    print(f"draft answer-> {response}")
    return {
        **state,
        "draft_answer": response
    }



def human_review_node(state:AgentState):
    """simulate human review
    """
    print(f"human review-> {state['draft_answer']}")
    approved = input("approve answer? (y/n): ").strip().lower()
    if approved == "y":
   
        return {
            **state,
            "approved": approved,
            
        }
    else:
        feedback = input("provide feedback for revision: ")
        return {
            **state,
            "approved": False,
            "feedback": state["feedback"] + [feedback]
        }
    

def finailize_node(state:AgentState):
    """finalize answer based on human review
    """
    print("approved sending final answer")
    return {
        **state,
        "final_answer": state['draft_answer']
        
    }

def revise_node(state:AgentState):
    """ revise answer if rejected"""

    print("revise answer")
    feedback_text = "\n".join(state['feedback'])
    llm_promopt= f"""The following answer was rejected by human review. Please revise it to address potential issues and improve it.
Draft Answer: {state['draft_answer']}
Feedback from human review: {feedback_text}
Provide a revised answer that is more likely to be approved.
    """
    revised_answer = llm.invoke(llm_promopt).content
    
    return {
        **state,
        "draft_answer": revised_answer,    
    }


def route(state:AgentState):
    
    return "finalize" if state["approved"] else "revise"


workflow = StateGraph(AgentState)
workflow.add_node("draft", draft_node)
workflow.add_node("human_review", human_review_node)
workflow.add_node("finalize", finailize_node)
workflow.add_node("revise", revise_node)

workflow.add_edge(START, "draft")
workflow.add_edge("draft", "human_review")

workflow.add_conditional_edges(
    "human_review",
    route,
    {"finalize": "finalize", "revise": "revise"}

)
workflow.add_edge("revise", "human_review")
workflow.add_edge("finalize", END)


app = workflow.compile()

graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
    )
with open("tool_calling_workflow.png", "wb") as f:    
    f.write(graph_image)    


initial_state = {
    "query": "explain langgraph in simple terms",
    "draft_answer": "",
    "feedback": [],
    "approved": False,
    "final_answer": ""

}

result = app.invoke(initial_state)
print("Final Answer:", result["final_answer"])



