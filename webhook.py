
import os
import hmac
import hashlib
import asyncio

from fastapi import FastAPI, Request, HTTPException
from prefect.deployments import run_deployment

app = FastAPI()

# Secret partagé entre GitHub et notre application
WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET")


@app.get("/")
def home():
    return {"message": "GitHub Webhook Receiver is running!"}


@app.post("/webhook")
async def github_webhook(request: Request):

    # 1. Vérifier la signature GitHub
    signature = request.headers.get("X-Hub-Signature-256")

    if not WEBHOOK_SECRET or not signature:
        raise HTTPException(status_code=401, detail="Unauthorized")

    body = await request.body()

    expected_signature = "sha256=" + hmac.new(
        WEBHOOK_SECRET.encode(),
        body,
        hashlib.sha256
    ).hexdigest()

    if not hmac.compare_digest(signature, expected_signature):
        raise HTTPException(status_code=401, detail="Invalid signature")

    # 2. Vérifier qu'il s'agit d'un push
    event = request.headers.get("X-GitHub-Event")

    if event != "push":
        return {"message": "Event ignored"}

    # 3. Déclencher le flow Prefect
    data = await request.json()

    if data.get("ref") != "refs/heads/main":
        return {"message": "Branch ignored"}

    await asyncio.to_thread(
        run_deployment,
        name="code/code-manual",
        timeout=0
    )

    return {"message": "Prefect deployment triggered successfully"}
