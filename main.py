from fastapi import FastAPI
from model import data, get_recommendations

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Recommendation System API is running"}

@app.get("/recommend/{index}")
def recommend(index: int):
    if index >= len(data):
        return {"error": "Index out of range"}

    results = get_recommendations(index)
    return {
        "input_index": index,
        "recommendations": results
    }