from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv
load_dotenv()
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"


llm = ChatOpenAI(model="gpt-4", temperature=0)

class AgentState(TypedDict):
    query:str
    tool:str
    response:str




def decide_tool(state:AgentState)->AgentState:
    query = state["query"]

    prompt = f"""
    Decide which tool to use to answer the following query. 
    Tools:
    - answer: for general questions
    - calculator: for math calculations
    - weather: for weather information

    Query: {query}

    Respond with only one word: "answer", "calculator", or "weather".
    """
    tool_choice = llm.invoke(prompt).content.strip().lower()

    print(f"LLM Tool Choice: {tool_choice}")

    return {
        **state,
        "tool": tool_choice
    }



def answer(state:AgentState)->AgentState:
    prompt = f"""    Answer the following query clearly and completely:
    Query: {state['query']}

    Respond with a clear and complete answer.
    """
    answer = llm.invoke(prompt)

    return {
        **state,
        "response": f"Answering clearly: {state['query']}\n{answer.content.strip()}"
    }

def calculator_tool(query:str)->str:
    llm_prompt = f"""Calculate the result of the following expression:
    {query} 
    Respond with only the final result."""
    result = llm.invoke(llm_prompt).content.strip()
    return result


def calculator(state:AgentState)->AgentState:
    result=calculator_tool(state["query"])
    return {
        **state,
        "response": f"Calculator result: {result}"
    }


def weather_tool(query:str)->str:
    llm_prompt = f"""Provide the current weather information for the following location:
    {query} 
    Respond with only the weather information."""
    result = llm.invoke(llm_prompt).content.strip()
    return result

def weather(state:AgentState)->AgentState:
    result=weather_tool(state["query"])
    return {
        **state,
        "response": f"Weather information: {result}"
    }


state =StateGraph(AgentState)

state.add_node("decide_tool",decide_tool)
state.add_node("answer",answer)
state.add_node("calculator",calculator)
state.add_node("weather",weather)

state.add_edge(START,"decide_tool")
state.add_edge("decide_tool","answer",condition=lambda s: s["tool"]=="answer")
state.add_edge("decide_tool","calculator",condition=lambda s: s["tool"]=="calculator")
state.add_edge("decide_tool","weather",condition=lambda s: s["tool"]=="weather")
state.add_edge("answer",END)
state.add_edge("calculator",END)
state.add_edge("weather",END)

app = state.compile()

#draw graph
graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
    )
with open("tool_calling_workflow.png", "wb") as f:    
    f.write(graph_image)    


initial_state={
    "query":"20+30*50"
}

result=app.invoke(initial_state)
print("Final Result:", result["response"])

