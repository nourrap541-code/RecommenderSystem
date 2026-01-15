from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from bakery_recommender import BakeryRecommender
import requests

app = FastAPI()

class Bakery(BaseModel):
    id: int
    name: str
    latitude: float
    longitude: float
    weighted_rating: float
    description: Optional[str] = None
    image_url: Optional[str] = None
    city: Optional[str] = None

class User(BaseModel):
    latitude: float
    longitude: float

class RecommendationPayload(BaseModel):
    user: User
    bakeries: List[Bakery]
    limit: Optional[int] = 5

@app.post("/recommend")
async def get_recommendations():
    try:
        # 🔹 استدعاء الباك إند لجلب بيانات المستخدم والمخابز
        laravel_response = requests.get("http://127.0.0.1:8000/api/recommendation-data")
        if laravel_response.status_code != 200:
            raise HTTPException(status_code=500, detail="فشل تحميل البيانات من الباك إند")
        payload = RecommendationPayload(**laravel_response.json())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ في الاتصال أو في البيانات: {str(e)}")

    # 🔹 تجهيز البيانات
    user_lat = payload.user.latitude
    user_lon = payload.user.longitude
    bakeries_list = [b.dict() for b in payload.bakeries]

    if len(bakeries_list) < 1:
        raise HTTPException(status_code=400, detail="قائمة المخابز فارغة")

    # 🔹 تشغيل محرك التوصية
    engine = BakeryRecommender(bakeries_list)
    kfound = engine.train_clusters()
    results = engine.get_recommendations(user_lat, user_lon, top_n=payload.limit)

    return {
        "status": "success",
        "optimal_clusters": int(kfound),
        "data": results
    }