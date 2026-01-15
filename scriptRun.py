import json
from bakery_recommender import BakeryRecommender

output_path = r"C:\Users\VICTUS\Desktop\recommendationsSystem\datasetForWorking\filtered_bakeries_clean_array.json"
with open(output_path, "r", encoding='utf-8') as f:
    data = json.load(f)

engine = BakeryRecommender(data)
k_found = engine.train_clusters()

u_lat, u_lon = 39.95,  -75.16
results = engine.get_recommendations(u_lat, u_lon)

print(f"✅ split data to :{k_found} clusters.")
print(f"🏆best nominations nearpy :")
for i, b in enumerate(results, 1):
    print(f"{i}. {b['name']} |distance : {b['distance_km']}km | rating : {b['weighted_rating']} | score : {b['final_score']}")