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
    research:str
    analysis:str
    final_answer:str



def researcher(state:AgentState):
    response=llm.invoke(f"""research and gather key facts about : {state['query']}""")

    return {
        **state,
        "research":response.content
    }




def analyst(state:AgentState):
    response=llm.invoke(f"""analaze the following research and extract the key insight : {state['research']}""")

    return {
        **state,
        "analysis":response.content
    }


def writer(state:AgentState):
    response=llm.invoke(f"""using the followig analysis write a clear and concise final answer : {state['analysis']}""")

    return {
        **state,
        "final_answer":response.content
    }



workflow=StateGraph(AgentState)

workflow.add_node("research",researcher)
workflow.add_node("analyst",analyst)
workflow.add_node("writer",writer)


workflow.add_edge(START,"researcher")
workflow.add_edge("researcher","analyst")
workflow.add_edge("writer",END)

app=workflow.compile()

graph_image = app.get_graph().draw_mermaid_png(
    draw_method=MermaidDrawMethod.PYPPETEER
    )
with open("multi-agent_workflow.png", "wb") as f:    
    f.write(graph_image)    



initial_state={
    "query":"what is the state of AI",
    "research":"",
    "analysis":"",
    "final_answer":""
}

result=llm.invoke(initial_state)

print(result)
