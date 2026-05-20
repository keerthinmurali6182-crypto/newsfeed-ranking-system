import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.model import load_model

app = FastAPI(
    title="Newsfeed Ranking Engine API",
    description="Backend API powered by PyTorch to score and rank newsfeed items.",
    version="1.0.0"
)

# 1. Initialize and load the model globally on startup
# Adjust input_dim if your model expects a different number of features
MODEL_PATH = "newsfeed_ranker.pth"
INPUT_DIM = 10 
model = load_model(model_path=MODEL_PATH, input_dim=INPUT_DIM)

# 2. Define the schema for incoming data packets
class PostFeatures(BaseModel):
    post_id: int
    features: list[float]

class RankingRequest(BaseModel):
    posts: list[PostFeatures]

# 3. Add a proper Root Route to fix the 404 error
@app.get("/")
def read_root():
    return {
        "status": "online",
        "message": "Newsfeed Ranking Engine API is running smoothly.",
        "documentation": "Go to http://127.0.0.1:8000/docs for the interactive UI."
    }

# 4. Add the Prediction Endpoint
@app.post("/predict")
def predict_rankings(payload: RankingRequest):
    if not payload.posts:
        raise HTTPException(status_code=400, detail="The list of posts cannot be empty.")
    
    ranked_results = []
    
    # Process inputs through the PyTorch model
    with torch.no_grad():
        for item in payload.posts:
            # Check feature dimension compatibility
            if len(item.features) != INPUT_DIM:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Post {item.post_id} features length must be exactly {INPUT_DIM}."
                )
            
            # Convert list to tensor and add batch dimension: shape [1, INPUT_DIM]
            input_tensor = torch.tensor([item.features], dtype=torch.float32)
            
            # Forward pass through the model to get raw score
            raw_score = model(input_tensor)
            
            # Extract item value from tensor
            score = raw_score.item()
            
            ranked_results.append({
                "post_id": item.post_id,
                "score": round(score, 4)
            })
            
    # Sort posts dynamically by score in descending order (highest score first)
    ranked_results.sort(key=lambda x: x["score"], reverse=True)
    
    return {"ranked_posts": ranked_results}