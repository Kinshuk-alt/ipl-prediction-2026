import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import warnings

# Disable warnings from sklearn/pandas
warnings.filterwarnings('ignore')

print("Starting server... initialising ML models. Please wait...")

# Import the prediction logic
# This will automatically trigger data loading and model training on startup
try:
    from src.train_and_predict import predict_match
except ImportError as e:
    print(f"Error importing ML script: {e}")
    predict_match = None

app = FastAPI(title="IPL 2026 Match Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:8000",
        "http://localhost:8000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class MatchRequest(BaseModel):
    team1: str
    team2: str
    venue: str
    toss_winner: str

@app.post("/api/predict")
async def get_prediction(req: MatchRequest):
    if not predict_match:
        raise HTTPException(status_code=500, detail="ML Models not initialized")
    
    # predict_match returns: predicted_winner, int(proj_score), t1_prob, t2_prob
    result = predict_match(req.team1, req.team2, req.venue, req.toss_winner)
    
    if result is None:
        raise HTTPException(status_code=400, detail="Invalid inputs. Check team or venue names.")
        
    winner, score, t1_p, t2_p = result
    
    return {
        "predicted_winner": winner,
        "projected_score": score,
        "team1_prob": float(t1_p),
        "team2_prob": float(t2_p)
    }

# Ensure static files directory exists before mounting
frontend_path = os.path.join(os.path.dirname(__file__), '..', 'frontend')

app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(frontend_path, "index.html"))

@app.get("/{filename}")
async def serve_file(filename: str):
    file_path = os.path.join(frontend_path, filename)
    if os.path.isfile(file_path):
        return FileResponse(file_path)
    raise HTTPException(status_code=404, detail="File not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="127.0.0.1", port=8000, reload=True)
