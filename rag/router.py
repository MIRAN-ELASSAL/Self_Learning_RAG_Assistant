
#user input ->intent classification ( llm choose between explain and generate)
# if explain → LLM direct , if generate → RAG pipeline
from rag.configuration import generate_with_openrouter
from rag.system_prompt import EXPLAIN_SYSTEM_PROMPT


def classify_intent(query: str) -> str:
    """
    Hybrid deterministic + LLM intent classifier.
    """

    q = query.strip().lower()

    generate_keywords = [
        "write", "create", "implement",
        "generate", "build", "modify",
        "optimize", "improve", "add",
        "update", "refactor"
    ]

    explain_keywords = [
        "what is", "explain", "define",
        "describe", "meaning"
    ]

    # If query contains any generate keyword → Generate
    if any(word in q for word in generate_keywords):
        return "Generate"

    # If query contains explain patterns → Explain
    if any(word in q for word in  explain_keywords):
        return "Explain"

    # Fallback to LLM if unclear
    result = generate_with_openrouter(
        "Classify as Explain or Generate. Return one word only.",
        query
    )

    result = result.strip().lower()

    if "generate" in result:
        return "Generate"
    return "Explain"

def explain_query(query: str):

    prompt = f"""
Explain the following clearly:

{query}
"""

    return generate_with_openrouter(
        EXPLAIN_SYSTEM_PROMPT,
        prompt
    )