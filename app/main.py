from rag.vectordb import load_vectorstore
from rag.dataset_loader import load_dataset_to_db
from graph.graph_builder import build_graph
from graph.utilities import multiline_input
from fastapi import FastAPI
from app.rr_models import QueryRequest, QueryResponse
from rag.self_learning import learn_new_function
from app.rr_models import TeachRequest

from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi import Request

# Create FastAPI app
app = FastAPI(title="Self-Learning RAG API")

# Templates folder
templates = Jinja2Templates(directory="templates")

# Homepage
@app.get("/", response_class=HTMLResponse)
def homepage(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

# Global references
graph = None
vectordb = None


@app.on_event("startup")
def startup_event():
    global graph, vectordb

    vectordb = load_vectorstore()

    if vectordb._collection.count() == 0:
        load_dataset_to_db(vectordb)

    graph = build_graph()


@app.post("/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest):

    state = {
        "query": request.prompt,
        "intent": None,
        "retrieved_docs": None,
        "response": None
    }

    result = graph.invoke(state)

    return QueryResponse(
        mode=result["intent"],
        response=result["response"],
        teach_required=result.get("teach_required", False)
    )

@app.post("/teach")
def teach_endpoint(request: TeachRequest):
    learn_new_function(vectordb, request.name, request.code, request.explanation)

    return {
        "message": f"Function '{request.name}' learned successfully"
    }