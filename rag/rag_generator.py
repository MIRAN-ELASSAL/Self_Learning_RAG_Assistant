from rag.vectordb import load_vectorstore
from rag.configuration import generate_with_openrouter
from rag.system_prompt import CODE_SYSTEM_PROMPT

# retrieve similar problems
def retrieve_similar_tasks(vectordb, query: str, k: int = 3):
    """
    Retrieve top-k similar HumanEval tasks from vector database.
    """
    #vectordb = load_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


# Build USER Prompt (Only Context + Task)

def build_user_prompt(user_task: str, docs):

    formatted_context = ""

    for doc in docs:

        # HumanEval dataset document
        if "canonical_solution" in doc.metadata:
            formatted_context += f"""
Problem:
{doc.page_content}

Reference Solution:
{doc.metadata['canonical_solution']}
------------------------------------
"""

        # User-taught function
        else:
            formatted_context += f"""
User Learned Knowledge:
{doc.page_content}
------------------------------------
"""

    return f"""
Below are relevant programming examples and knowledge:

{formatted_context}

Now write a complete Python function for this task:

{user_task}

Rules:
- Return ONLY the full function.
- Do not add explanations.
- Include proper docstring.
"""

def generate_code_with_rag(user_task: str):
    """
    Full RAG pipeline:
    Retrieve → Build Prompt → Generate with OpenRouter
    """

    docs = retrieve_similar_tasks(user_task)
    user_prompt = build_user_prompt(user_task, docs)

    return generate_with_openrouter(
        CODE_SYSTEM_PROMPT ,
        user_prompt
    )


if __name__ == "__main__":

    task = input("Enter programming task: ")

    print("\nRetrieving similar tasks...\n")

    code = generate_code_with_rag(task)

    print("\nGenerated Code:\n")
    print(code)