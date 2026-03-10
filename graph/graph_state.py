from typing import TypedDict, Optional, List
from langchain_core.documents import Document

class GraphState(TypedDict):
    query: str
    intent: Optional[str]
    retrieved_docs: Optional[List[Document]]
    response: Optional[str]
    teach_required: bool