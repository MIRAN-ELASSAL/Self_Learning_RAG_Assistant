from pydantic import BaseModel

class QueryRequest(BaseModel):
    prompt: str

class QueryResponse(BaseModel):
    mode: str
    response: str
    teach_required: bool = False
class TeachRequest(BaseModel):
    name: str
    code: str
    explanation: str