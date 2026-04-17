from typing import TypedDict,List
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.runnables.graph import MermaidDrawMethod
import os
from dotenv import load_dotenv
import requests
load_dotenv()
os.environ["PYPPETEER_CHROMIUM_REVISION"] = "1263111"


llm = ChatOpenAI(model="gpt-4", temperature=0)


@tool
def calculator_tool(expression: str) -> str:
    """Calculate the result of a math expression."""
    try:
        return str(eval(expression))  
    except Exception as e:  
        return f"Error evaluating expression: {e}"
        
@tool
def weather_tool(location: str) -> str:
   """Get current weather for a city"""
   try:
       geo_url = "https://geocoding-api.open-meteo.com/v1/search"
       geo_resp = requests.get(geo_url, params={"name": location, "count": 1}, timeout=10)
       geo_data = geo_resp.json()


       if not geo_data.get("results"):
           return f"Could not find location: {location}"


       place = geo_data["results"][0]
       lat, lon = place["latitude"], place["longitude"]
       city_name = place.get("name", location)
       country = place.get("country", "")


       weather_url = "https://api.open-meteo.com/v1/forecast"
       weather_resp = requests.get(
           weather_url,
           params={
               "latitude": lat,
               "longitude": lon,
               "current_weather": True,
           },
           timeout=10,
       )


       data = weather_resp.json()
       cw = data.get("current_weather", {})


       return f"Weather in {city_name}, {country}: {cw}"
   except Exception as e:
       return f"Error fetching weather for {location}: {e}"


tools=[calculator_tool, weather_tool]
llm_with_tools=llm.bind_tools(tools)


class AgentState(TypedDict):
    query:str
    messages:List
    result:str



def agent_node(state:AgentState)->AgentState:
    print("agent thinking...")

    messages =list(state["messages"])
    tool_map ={t.name:t for t in tools}

    while True:
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        print("******")

        print(f"response tool calls: {response.tool_calls}")

        if not response.tool_calls:
            print("No tool calls, breaking loop.")
            break

        for tool_call in response.tool_calls:
            tool_name=tool_call["name"]
            tool_args=tool_call["args"]
            tool_call_id=tool_call["id"]

            tool_fn =tool_map[tool_name]
            tool_result=tool_fn.invoke(tool_args)


            messages.append({
                "role":"tool",
                "content":tool_result,
                "name": tool_name,
                "tool_call_id":tool_call_id
            })


    return {
        **state,
        "messages": messages,
        "result": messages[-1]["content"] if messages else ""
    }

        
workflow = StateGraph(AgentState)
workflow.add_node("agent", agent_node)
workflow.add_edge(START, "agent")
workflow.add_edge("agent", END)


app= workflow.compile()

graph_image = app.get_graph().draw_mermaid_png(
   draw_method=MermaidDrawMethod.PYPPETEER
)
with open("tool_calling_workflow.png", "wb") as f:
    f.write(graph_image)

initial_state={
    "query":"What is the current weather in New York",
    "messages":[],
    "result":""
}
result=app.invoke(initial_state)
print("Final Result:", result["result"])





