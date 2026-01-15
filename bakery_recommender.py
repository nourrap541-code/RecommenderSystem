import math
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from kneed import KneeLocator

class BakeryRecommender:
    def __init__(self, bakeries_data):
        self.bakeries = bakeries_data
        self.scaler = StandardScaler()
        self.kmeans = None
        self.coords = np.array([[b["latitude"], b["longitude"]] for b in self.bakeries])
        self.scaled_coords = None

    def _calculate_haversine(self, lat1, lon1, lat2, lon2):
        R = 6371
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        d_phi = math.radians(lat2 - lat1)
        d_lambda = math.radians(lon2 - lon1)
        a = math.sin(d_phi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2)**2
        return R * (2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))

    def train_clusters(self):
        self.scaled_coords = self.scaler.fit_transform(self.coords)
        inertias = []
        K = range(1, min(len(self.bakeries), 11))
        for k in K:
            model = KMeans(n_clusters=k, random_state=42, n_init=10)
            model.fit(self.scaled_coords)
            inertias.append(model.inertia_)

        knee = KneeLocator(K, inertias, curve="convex", direction="decreasing")
        optimal_k = knee.knee if knee.knee else 3

        self.kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
        labels = self.kmeans.fit_predict(self.scaled_coords)

        for i, bakery in enumerate(self.bakeries):
            bakery["cluster"] = int(labels[i])

        return optimal_k

    def get_recommendations(self, user_lat, user_lon, top_n=5, max_dist=15):
        if self.kmeans is None:
            raise ValueError("Model not trained. Call train_clusters() first.")

        user_coords_scaled = self.scaler.transform([[user_lat, user_lon]])
        dist_to_centers = np.linalg.norm(self.kmeans.cluster_centers_ - user_coords_scaled, axis=1)
        target_clusters = np.argsort(dist_to_centers)[:2]

        recommendations = []
        for bakery in self.bakeries:
            if bakery["cluster"] in target_clusters:
                dist = self._calculate_haversine(user_lat, user_lon, bakery["latitude"], bakery["longitude"])
                if dist <= max_dist:
                    dist_score = math.exp(-0.4 * dist)
                    rating_score = (bakery.get("weighted_rating", 0) / 5.0)
                    final_score = (0.7 * dist_score) + (0.3 * rating_score)

                    bakery_copy = bakery.copy()
                    bakery_copy["distance_km"] = round(dist, 2)
                    bakery_copy["final_score"] = round(final_score, 4)
                    recommendations.append(bakery_copy)

        return sorted(recommendations, key=lambda x: x["final_score"], reverse=True)[:top_n]