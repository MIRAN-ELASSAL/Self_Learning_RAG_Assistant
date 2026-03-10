
#taking HumanEval problems → converting them to embeddings → storing them in a vector database (Chroma)

from langchain_community.vectorstores import Chroma
from rag.embeddings import load_embeddings
from rag.dataset_loader import load_humaneval_documents
import os


def build_vectorstore():

    documents = load_humaneval_documents()
    embeddings = load_embeddings()

    vectordb = Chroma.from_documents( #create vector database
        documents,
        embedding=embeddings,
        persist_directory="./humaneval_db"
    )

    vectordb.persist() #saves tha database permanently instead of being in RAM only
    print("Vector DB built successfully")


def load_vectorstore():

    embeddings = load_embeddings()

    vectordb = Chroma(
        persist_directory="./humaneval_db",
        embedding_function=embeddings
    )

    return vectordb


if __name__ == "__main__":
    #build if DB does not exist
    if not os.path.exists("../humaneval_db"):
        build_vectorstore()
    else:
        print("Vector DB already exists")