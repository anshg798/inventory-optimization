import os
import json
import ast
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import List, Optional
from groq import Groq

load_dotenv()

# --- API Keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)

app = FastAPI(title="Inventory Optimization API", version="1.0")

# ------------------ INPUT MODELS ------------------
class MaterialItem(BaseModel):
    name: str
    current_stock: float
    avg_monthly_consumption: float
    forecast_demand_next_month: float
    lead_time_days: int
    cost_per_unit: float
    criticality: Optional[str] = "medium"  # low, medium, high

class OptimizationRequest(BaseModel):
    materials: List[MaterialItem]
    simulation_scenario: Optional[str] = "base"  # e.g., "demand +20%", "budget -10%"

# ------------------ EXTERNAL UTILITIES ------------------
def fetch_price_trend(material_name: str):
    """Use SerpAPI to get current price trends (e.g., steel, copper, cement)"""
    try:
        params = {
            "engine": "google",
            "q": f"{material_name} price trend India",
            "api_key": SERPAPI_KEY,
        }
        response = requests.get("https://serpapi.com/search", params=params)
        data = response.json()
        snippet = data.get("organic_results", [{}])[0].get("snippet", "No data available.")
        return snippet
    except Exception as e:
        return f"Price trend unavailable: {str(e)}"

def query_groq(prompt: str):
    """Query GroqCloud LLaMA-3.1-8b-instant model"""
    try:
        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}]
        )
        return completion.choices[0].message.content
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Groq API error: {str(e)}")

# ------------------ MAIN ENDPOINT ------------------
@app.post("/optimize_inventory")
def optimize_inventory(request: OptimizationRequest):
    try:
        # --- Step 1: Construct intelligent prompt for LLaMA ---
        materials_json = json.dumps([m.dict() for m in request.materials], indent=2)
        prompt = f"""
You are an expert supply chain AI system.
Return STRICT JSON ONLY. Do NOT include explanations or extra text.
Given the following material data and forecasted demand, compute:
1. Recommended reorder point for each material
2. Safety stock level
3. Optimal stock to maintain for the next month
4. Highlight cost and risk factors
Scenario: {request.simulation_scenario}

Return JSON in this format:
[
  {{
    "name": "",
    "recommended_reorder_point": 0,
    "optimal_stock_level": 0,
    "safety_stock": 0,
    "comment": ""
  }}
]

Material data:
{materials_json}
"""

        # --- Step 2: Query Groq ---
        groq_output = query_groq(prompt)

        # --- Step 3: Parse safely ---
        try:
            final_output = json.loads(groq_output)
        except json.JSONDecodeError:
            try:
                # fallback for Python-style list/dict
                final_output = ast.literal_eval(groq_output)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Failed to parse Groq output: {groq_output}")

        # --- Step 4: Add live price trend ---
        for item in final_output:
            trend = fetch_price_trend(item["name"])
            item["price_trend_info"] = trend

        return {"scenario": request.simulation_scenario, "optimized_inventory": final_output}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"message": "Inventory Optimization API running successfully!"}
