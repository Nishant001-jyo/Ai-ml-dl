
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "mall_customers.csv")


def main():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    print(f"Loaded {len(df)} customers")

    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    X = df[features]
    X_scaled = StandardScaler().fit_transform(X)

    # Elbow method + silhouette score to pick K
    inertias, sil_scores, ks = [], [], list(range(2, 10))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    best_k = ks[sil_scores.index(max(sil_scores))]
    print(f"Best K by silhouette score: {best_k} (score={max(sil_scores):.3f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(ks, inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(ks, sil_scores, marker="o", color="green")
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"best K={best_k}")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("K")
    axes[1].legend()
    os.makedirs("output", exist_ok=True)
    fig.tight_layout()
    fig.savefig("output/k_selection.png", dpi=120)

    final_km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df["Cluster"] = final_km.fit_predict(X_scaled)

    print("\nSegment profiles (mean values):")
    profile = df.groupby("Cluster")[features].mean().round(1)
    profile["Count"] = df["Cluster"].value_counts().sort_index()
    print(profile)

    fig2, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(df["Annual Income (k$)"], df["Spending Score (1-100)"],
                          c=df["Cluster"], cmap="tab10")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.set_title(f"Customer Segments (K={best_k})")
    fig2.savefig("output/segments.png", dpi=120)

    joblib.dump({"model": final_km, "scaler": StandardScaler().fit(X)}, "output/segmentation_model.joblib")
    df.to_csv("output/customers_with_segments.csv", index=False)
    print("\nSaved -> output/k_selection.png, output/segments.png, output/customers_with_segments.csv")


if __name__ == "__main__":
    main()
