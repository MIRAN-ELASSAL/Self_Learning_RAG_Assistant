from datasets import load_dataset
from langchain_core.documents import Document

def load_humaneval_documents():
    """
    Load HumanEval dataset and convert to LangChain Documents.

    Retrieval is based ONLY on problem prompt.
    Canonical solution and test code are stored in metadata
    for RAG context injection and evaluation.
    """

    dataset = load_dataset("openai/openai_humaneval")

    documents = []

    for item in dataset["test"]:
        task_id = item["task_id"]
        prompt = item["prompt"].strip()
        solution = item["canonical_solution"].strip()
        test_code = item["test"].strip()

        documents.append(
            Document(
                # Only problem prompt is embedded
                page_content=prompt,

                # Store everything else in metadata
                metadata={
                    "task_id": task_id,
                    "canonical_solution": solution,
                    "test_code": test_code
                }
            )
        )

    return documents


def load_dataset_to_db(vectordb):
    """
    Load HumanEval dataset and store into vector database.
    """

    documents = load_humaneval_documents()

    vectordb.add_documents(documents)
    vectordb.persist()

    print("HumanEval dataset loaded into vector DB.")