"""
unsupervisedLearning.py
Clustering esplorativo su condizioni meteo/temporali per individuare
regimi tipici. Analisi descrittiva, non usata come target predittivo
(evita la circolarita' cluster->classificazione).
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')


CLUSTERING_FEATURES = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'hour', 'day_of_week', 'month'
]


def preprocess_for_clustering(df):
    X = df[CLUSTERING_FEATURES].copy()
    scaler = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=CLUSTERING_FEATURES)
    return X_scaled, scaler


def select_k_via_silhouette(X_scaled, k_range=range(2, 8), sample_size=5000,
                             random_state=42):
    # Sceglie k massimizzando la silhouette, su un campione (metrica O(n^2))
    scores = []
    rng = np.random.RandomState(random_state)
    sample_idx = rng.choice(len(X_scaled), size=min(sample_size, len(X_scaled)),
                             replace=False)
    X_sample = X_scaled.iloc[sample_idx]

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels_sample = km.fit_predict(X_sample)
        score = silhouette_score(X_sample, labels_sample)
        scores.append(score)
        print(f"  k={k}: silhouette={score:.4f}")

    best_k = list(k_range)[int(np.argmax(scores))]
    return best_k, scores


def plot_silhouette_scores(k_range, scores, save_path='results/figures/01_silhouette_scores.png'):
    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), scores, 'bo-', linewidth=2)
    plt.xlabel('k (numero di cluster)')
    plt.ylabel('Silhouette score')
    plt.title('Scelta di k tramite Silhouette Score\n(clustering esplorativo, NON usato come target)')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Salvato: {save_path}")


def profile_clusters(df, labels, save_path='results/tables/01_cluster_profiles.csv'):
    df_prof = df.copy()
    df_prof['cluster'] = labels
    profile = df_prof.groupby('cluster').agg(
        n_esempi=('traffic_volume', 'size'),
        temp_media=('temp', 'mean'),
        rain_medio=('rain_1h', 'mean'),
        volume_medio=('traffic_volume', 'mean'),
        volume_std=('traffic_volume', 'std'),
        pct_weekend=('day_of_week', lambda x: (x >= 5).mean() * 100),
        pct_rush_hour=('hour', lambda x: (((x >= 6) & (x <= 9)) | ((x >= 16) & (x <= 19))).mean() * 100),
    ).round(2)
    profile.to_csv(save_path)
    print(f"Salvato: {save_path}")
    return profile


if __name__ == "__main__":
    df = pd.read_csv('data/processed/traffic_with_kb_features.csv', parse_dates=['date_time'])

    print("Preprocessing per clustering...")
    X_scaled, scaler = preprocess_for_clustering(df)

    print("\nSelezione k tramite silhouette score:")
    k_range = range(2, 8)
    best_k, scores = select_k_via_silhouette(X_scaled, k_range)
    print(f"\nk scelto: {best_k}")
    plot_silhouette_scores(k_range, scores)

    print(f"\nClustering finale con k={best_k}...")
    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)

    profile = profile_clusters(df, labels)
    print("\nProfilo dei cluster (regimi di traffico/meteo):")
    print(profile)

    df['weather_time_regime'] = labels
    df.to_csv('data/processed/traffic_with_regime.csv', index=False)
    print("\nSalvato: data/processed/traffic_with_regime.csv")
