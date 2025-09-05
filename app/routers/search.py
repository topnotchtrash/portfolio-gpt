from fastapi import APIRouter, HTTPException, Query
from app.services.retriever import retrieve, IndexNotReady

router = APIRouter(prefix="/search", tags=["search"])

@router.get("")
def search(q: str = Query(..., min_length=2), k: int = 5):
    try:
        return {"query": q, "k": k, "results": retrieve(q, k)}
    except IndexNotReady as e:
        raise HTTPException(status_code=503, detail=str(e))
