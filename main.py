from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import cohere
import os

app = FastAPI()

# Enable CORS so Lovable frontend can connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for demo, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Setup Cohere client
co = cohere.Client(os.environ["COHERE_API_KEY"])

class Query(BaseModel):
    question: str

@app.post("/chat")
async def chat(query: Query):
    finops_data = """
    Current Cloud Spend: $3.2M (AWS $2M, Azure $800k, GCP $400k)
    SaaS Spend: Salesforce $240k, Slack $120k, Zoom $60k
    Anomaly: DevOps spend up 40% MoM due to scaling in Q3.
    """

    system_prompt = f"""
    You are FinOps Copilot, a FinOps assistant.
    Use the following data when answering:
    {finops_data}
    Be concise, actionable, and cost-focused.
    """

    response = co.chat(
        model="command-r-plus",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query.question}
        ]
    )

    return {"answer": response.text}
