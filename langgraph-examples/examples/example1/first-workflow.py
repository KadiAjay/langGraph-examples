from langgraph.graph import StateGraph, MessagesState, START, END


def mock_llm(state):
    print("Mock LLM received messages:", state["messages"])
   
    state["messages"].append({"role": "ai", "content": "hello world"})
    return state


graph = StateGraph(MessagesState)


graph.add_node("mock_llm", mock_llm)


graph.add_edge(START, "mock_llm")
graph.add_edge("mock_llm", END)


graph = graph.compile()
graph_image = graph.get_graph().draw_mermaid_png()
with open("first-workflow.png","wb") as f:
    f.write(graph_image)


initial_state = {"messages": [{"role": "user", "content": "Hi there!"}]}
result = graph.invoke(initial_state)

print("Final state:", result)