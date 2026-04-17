from typing import TypedDict,List, Annotated
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.runnables.graph import MermaidDrawMethod
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

import os
from dotenv import load_dotenv
import requests
load_dotenv()

os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"

llm = ChatOpenAI(model="gpt-4", temperature=0)

class AgentState(TypedDict):
    query:str
    thought:str
    action:str
    observation:str
    final_answer:str



def search_tool(query:str)->str:
    return f"""Search results for '{query}':langGraph is a framwork for building LLM agents with complex reasoning and tool use. It provides a graph-based interface for defining agent workflows, managing state, and integrating tools. It is designed to be flexible and extensible, 
    allowing developers to create sophisticated agents that can perform a wide range of tasks."""


def calculator_tool(expression:str)->str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error evaluating expression: {e}"
    


def think_node(state:AgentState):
    """llm decide next action
    """
    prompt= f"""
    you are an agent .decide next step:
    Query: {state['query']}
    previous observation: {state['observation']}

    choose one :
    -search
    -calculate
    -finish

    rspond with one word.
    """
    

    action =llm.invoke(prompt).content.strip().lower()


    print(f"thought-> {action}")

    return {
        **state,
        "action": action
    }

def act_node(state:AgentState):
    """execute action and get observation
    """
    action = state["action"]
    if action=="search":
        result=search_tool(state["query"])

       
    elif action =="calculate":
        result=calculator_tool(state["query"])
    else:
        result="no action executed."


    print(f"action ->{action}")
    print(f"observation ->{result}")


    return {
        **state,
        "observation": result
    }   



def answer_node(state:AgentState):
    """generate final answer based on query and observation
    """
    response=llm.invoke(
        f"answer the query thi info: {state['observation']}"

    ).content
    

    return {
        **state,
        "final_answer": response
    }


def router(state:AgentState):
    if state["action"]=="finish":
        return "answer"
    return "act"



workflow = StateGraph(AgentState)
workflow.add_node("think", think_node)
workflow.add_node("act", act_node)
workflow.add_node("answer", answer_node)

workflow.add_edge(START,"think")
workflow.add_conditional_edges(
    "think",
router, 
{"act": "act", "answer": "answer"}
)

workflow.add_edge("act","think")
workflow.add_edge("answer", END)


app = workflow.compile()



graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
    )
with open("simple_react_agent.png", "wb") as f:    
    f.write(graph_image)  


    initial_state={
        "query":"What is the current weather in New York",
        "thought":"",
        "action":"",
        "observation":"",
        "final_answer":""
    }

    result=app.invoke(initial_state)
    print("Final Result:", result["final_answer"])