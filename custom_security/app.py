
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

import pandas as pd

from log_analyzer import analyze_logs
from rag_engine import index_knowledge, search_knowledge, generate_answer

app = FastAPI(
    title="AI Cybersecurity Assistant",
    description="Detect suspicious login activity and investigate it using RAG.",
    version="1.0.0"
)


class SecurityLog(BaseModel):
    source_ip: str
    event_type: str


class LogRequest(BaseModel):
    logs: List[SecurityLog]


@app.get("/")
def home():
    return {"message": "AI Cybersecurity Assistant API is running"}


@app.post("/analyze")
def analyze(request: LogRequest):
    if not request.logs:
        raise HTTPException(
            status_code=400,
            detail="Please provide at least one security log."
        )

    try:
        records = [log.model_dump() for log in request.logs]
        df = pd.DataFrame(records)
        detections = analyze_logs(df)

        if detections.empty:
            return {
                "total_logs": len(records),
                "detections": []
            }

        index_knowledge()
        reports = []

        for _, detection in detections.iterrows():
            ip = detection["source_ip"]
            attempts = int(detection["failed_attempts"])
            severity = detection["severity"]

            question = (
                f"IP address {ip} has {attempts} failed login attempts. "
                "What should an analyst investigate next?"
            )

            knowledge = search_knowledge(question)
            answer = generate_answer(question, knowledge)

            reports.append({
                "source_ip": ip,
                "failed_attempts": attempts,
                "severity": severity,
                "investigation_guidance": answer,
                "sources": list({
                    item["source"] for item in knowledge
                })
            })

        return {
            "total_logs": len(records),
            "detections": reports
        }

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
