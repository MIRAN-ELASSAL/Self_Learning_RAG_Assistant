from langgraph.graph import StateGraph, END
from graph.graph_state import GraphState
from rag.router import classify_intent, explain_query
from rag.rag_generator import retrieve_similar_tasks, build_user_prompt
from rag.self_learning import retrieve_with_confidence, learn_new_function
from rag.configuration import load_llm
from rag.vectordb import load_vectorstore
from graph.utilities import multiline_input

llm = load_llm()
vectordb = load_vectorstore()

#Router Node
def router_node(state: GraphState):

    intent = classify_intent(state["query"]).lower()

    print("\n[Router Node]")
    print("User Query:", state["query"])
    print("Detected Intent:", intent)

    state["intent"] = intent

    return state

#Explain Node
def explain_node(state: GraphState):

    explanation = explain_query(state["query"])
    state["response"] = explanation

    return state

#Generate Node
def generate_node(state: GraphState):

    query = state["query"]
    cleaned_query = query.lower()

    # Remove generic instruction words that break similarity
    for word in ["write", "function", "implement", "create"]:
        cleaned_query = cleaned_query.replace(word, "")

    cleaned_query = cleaned_query.strip()

    doc, known = retrieve_with_confidence(vectordb, cleaned_query)

    # If system doesn't know the function
    if not known:
        state["response"] = "I don't know this function yet. Please teach me."
        state["teach_required"] = True
        return state

    # If the retrieved document is a user-taught function
    if doc.metadata.get("type") == "user_taught_function":
        state["response"] = doc.page_content
        return state

    # Otherwise generate using LLM
    docs = retrieve_similar_tasks(vectordb, query)
    user_prompt = build_user_prompt(query, docs)
    result = llm.invoke(user_prompt)

    state["response"] = result.content
    return state

#Response Node
def response_node(state: GraphState):
    return state


#Graph construction
def build_graph():

    workflow = StateGraph(GraphState)

    workflow.add_node("router", router_node)
    workflow.add_node("explain", explain_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("response", response_node)

    workflow.set_entry_point("router")

    workflow.add_conditional_edges(
        "router",
        lambda state: state["intent"],
        {
            "explain": "explain",
            "generate": "generate",
        }
    )

    workflow.add_edge("explain", "response")
    workflow.add_edge("generate", "response")
    workflow.add_edge("response", END)

    return workflow.compile()