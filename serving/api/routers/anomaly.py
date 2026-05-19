import asyncio
import logging
import os
import sys
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

logger = logging.getLogger("finsight.api.anomaly")

router = APIRouter()

WATCHLIST = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA",
    "JPM", "V", "MA", "WMT", "JNJ", "XOM", "PG", "CVX",
    "HD", "BAC", "KO", "PEP", "AVGO",
]


def _load_inference():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    from ai_core.ml.inference.anomaly_inference import predict_anomaly
    return predict_anomaly


@router.get("/batch/scan", summary="Scan all watchlist symbols for anomalies")
async def batch_anomaly_scan(min_score: float = 0.65) -> JSONResponse:
    predict_anomaly = _load_inference()
    loop = asyncio.get_running_loop()

    async def _scan_one(symbol: str):
        try:
            return await loop.run_in_executor(None, predict_anomaly, symbol)
        except Exception:
            return None

    results_raw = await asyncio.gather(*[_scan_one(s) for s in WATCHLIST])

    flagged = []
    for result in results_raw:
        if result is None:
            continue
        if result.get("ensemble_score", 0) >= min_score:
            flagged.append({
                "symbol":     result["symbol"],
                "score":      result["ensemble_score"],
                "severity":   result["severity"],
                "is_anomaly": result["is_anomaly"],
                "top_feature": (
                    result["shap_explanation"][0]["feature"]
                    if result.get("shap_explanation") else "unknown"
                ),
            })

    flagged.sort(key=lambda x: x["score"], reverse=True)
    return JSONResponse({
        "symbols_scanned": len(WATCHLIST),
        "flagged":         len(flagged),
        "min_score":       min_score,
        "results":         flagged,
    })


@router.get("/{symbol}", summary="Real-time anomaly check for a symbol")
async def get_anomaly(symbol: str) -> JSONResponse:
    predict_anomaly = _load_inference()
    t0 = time.monotonic()
    result = predict_anomaly(symbol.upper())
    result["api_latency_ms"] = round((time.monotonic() - t0) * 1000, 2)
    return JSONResponse(result)
