import logging
import os

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

logger = logging.getLogger("finsight.api.features")

router = APIRouter()


@router.get("/rankings", summary="Top symbols by sentiment index")
async def get_sentiment_rankings(n: int = 10) -> JSONResponse:
    import datetime
    import requests as req

    today = datetime.date.today().isoformat()
    feature_url = os.environ.get("FEATURE_API_URL", "http://localhost:8003")

    try:
        bullish = req.get(
            f"{feature_url}/rankings/sentiment_index",
            params={"n": n, "date": today, "order": "desc"},
            timeout=5,
        ).json()
        bearish = req.get(
            f"{feature_url}/rankings/sentiment_index",
            params={"n": n, "date": today, "order": "asc"},
            timeout=5,
        ).json()
        return JSONResponse({"bullish": bullish, "bearish": bearish, "date": today})
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))
