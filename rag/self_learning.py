from langchain_core.documents import Document

def retrieve_with_confidence(vectordb, query: str, k: int = 3):
    results = vectordb.similarity_search_with_score(query, k=k)

    if not results:
        return None, False

    best_doc, best_score = results[0]

    print("Best similarity score:", best_score)
    print("Top doc type:", best_doc.metadata.get("type"))

    # Always trust user learned functions
    if best_doc.metadata.get("type") == "user_taught_function":
        return best_doc, True

    # HumanEval tasks stricter threshold
    if best_score < 0.85:
        return best_doc, True

    return None, False



def ask_user_to_teach():

    return """
I don't know this function.
Please teach me by providing:

1. Function name
2. Code
3. Explanation
4. Example usage
"""

def learn_new_function(vectordb, name: str, code: str, explanation: str):
    """
    Store new function knowledge in Chroma vector DB.
    """

    document = f"""
Function Name: {name}

Code:
{code}

Explanation:
{explanation}
"""

    doc = Document(
        page_content=document,
        metadata={"type": "user_taught_function"}
    )

    vectordb.add_documents([doc])
    vectordb.persist() #saves the updated vector database to disk

