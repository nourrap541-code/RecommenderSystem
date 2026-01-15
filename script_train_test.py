import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import silhouette_score
from bakery_recommender import BakeryRecommender

# Load data
output_path = r"C:\Users\VICTUS\Desktop\recommendationsSystem\datasetForWorking\filtered_bakeries_clean_array.json"
with open(output_path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Split into train/test (80/20)
train_data, test_data = train_test_split(data, test_size=0.2, random_state=42)

# Train on training set
engine_train = BakeryRecommender(train_data)
k_train = engine_train.train_clusters()
labels_train = engine_train.kmeans.labels_
sil_score_train = silhouette_score(engine_train.scaled_coords, labels_train)

# Train on testing set
engine_test = BakeryRecommender(test_data)
k_test = engine_test.train_clusters()
labels_test = engine_test.kmeans.labels_
sil_score_test = silhouette_score(engine_test.scaled_coords, labels_test)

# User location
u_lat, u_lon = 39.95,  -75.16
test_results = engine_test.get_recommendations(u_lat, u_lon, top_n=5)

# Output
print(f"✅ Training clusters: {k_train}, Testing clusters: {k_test}")
print(f"🔍 Silhouette Score (Train): {sil_score_train:.2f}")
print(f"🔍 Silhouette Score (Test): {sil_score_test:.2f}")
print("📋 Top recommendations from the testing set:")
for i, b in enumerate(test_results, 1):
    print(f"{i}. {b['name']} | Distance: {b['distance_km']} km | Rating: {b['weighted_rating']} | Score: {b['final_score']}")