"""
main.py
Orchestratore della pipeline SmartTraffic-KB:
  1) trafficProlog.py - pulizia dataset, query su kb.pl via SWI-Prolog
  2) unsupervisedLearning.py - clustering esplorativo
  3) supervisedLearning.py - nested CV, confronto BASE vs BASE+KB
  4) bayesianNetwork.py - rete bayesiana con structure learning
"""
import pandas as pd
from sklearn.cluster import KMeans

from trafficProlog import load_and_clean, save_processed, derive_kb_features
from unsupervisedLearning import (
    preprocess_for_clustering, select_k_via_silhouette,
    plot_silhouette_scores, profile_clusters
)
from supervisedLearning import nested_cv_ablation, plot_ablation_comparison
from bayesianNetwork import discretize, evaluate_cv


def step_preprocessing_and_kb():
    print("\n" + "=" * 90)
    print("STEP 1/4 - Rappresentazione e Ragionamento: pulizia dataset + query Prolog")
    print("=" * 90)
    df = load_and_clean()
    save_processed(df)

    df_kb = derive_kb_features(df)
    df_kb.to_csv('data/processed/traffic_with_kb_features.csv', index=False)
    print("Salvato: data/processed/traffic_with_kb_features.csv")
    return df_kb


def step_clustering(df_kb):
    print("\n" + "=" * 90)
    print("STEP 2/4 - Apprendimento non supervisionato: clustering esplorativo")
    print("=" * 90)
    X_scaled, _ = preprocess_for_clustering(df_kb)

    k_range = range(2, 8)
    best_k, scores = select_k_via_silhouette(X_scaled, k_range)
    print(f"\nk scelto: {best_k}")
    plot_silhouette_scores(k_range, scores)

    kmeans = KMeans(n_clusters=best_k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_scaled)
    profile_clusters(df_kb, labels)

    df_kb = df_kb.copy()
    df_kb['weather_time_regime'] = labels
    df_kb.to_csv('data/processed/traffic_with_regime.csv', index=False)
    print("Salvato: data/processed/traffic_with_regime.csv")
    return df_kb


def step_supervised(df_regime, n_sample=7000, random_state=42):
    print("\n" + "=" * 90)
    print("STEP 3/4 - Apprendimento supervisionato con BK: nested CV (BASE vs BASE+KB)")
    print("=" * 90)
    df = df_regime
    if len(df) > n_sample:
        df = df.groupby(df['date_time'].dt.year, group_keys=False).apply(
            lambda g: g.sample(frac=n_sample / len(df_regime), random_state=random_state)
        ).reset_index(drop=True)
        print(f"Sottocampionato a {len(df)} righe (stratificato per anno)\n")

    print("Nested CV (5 outer x 3 inner fold) - confronto BASE vs BASE+KB\n")
    results = nested_cv_ablation(df, n_outer=5, n_inner=3, random_state=random_state)
    results.to_csv('results/tables/02_nested_cv_ablation.csv', index=False)
    print("\n" + "-" * 90)
    print(results[['Feature set', 'Modello', 'accuracy_mean', 'accuracy_std',
                    'f1_macro_mean', 'f1_macro_std']].to_string(index=False))
    print("\nSalvato: results/tables/02_nested_cv_ablation.csv")

    plot_ablation_comparison(results)
    return results


def step_bayesian_network(df_regime, n_sample=5000, random_state=42):
    print("\n" + "=" * 90)
    print("STEP 4/4 - Ragionamento probabilistico relazionale: rete bayesiana")
    print("=" * 90)
    df = df_regime
    if len(df) > n_sample:
        df = df.sample(n=n_sample, random_state=random_state).reset_index(drop=True)
        print(f"Sottocampionato a {len(df)} righe per la rete bayesiana\n")

    d = discretize(df)
    print("Cross-validation (5 fold) con structure learning ad ogni fold:\n")
    accs, f1s, edges_per_fold = evaluate_cv(d)

    print("\n" + "-" * 90)
    print(f"Accuracy: {sum(accs)/len(accs):.4f} +/- {pd.Series(accs).std(ddof=0):.4f}")
    print(f"F1 macro: {sum(f1s)/len(f1s):.4f} +/- {pd.Series(f1s).std(ddof=0):.4f}")

    print("\nStruttura appresa (esempio, primo fold):")
    for edge in edges_per_fold[0]:
        print(f"  {edge[0]} -> {edge[1]}")

    results_df = pd.DataFrame({
        'fold': range(1, len(accs) + 1), 'accuracy': accs, 'f1_macro': f1s
    })
    results_df.to_csv('results/tables/03_bayesian_network_cv.csv', index=False)
    print("\nSalvato: results/tables/03_bayesian_network_cv.csv")
    return results_df


def main():
    df_kb = step_preprocessing_and_kb()
    df_regime = step_clustering(df_kb)
    step_supervised(df_regime)
    step_bayesian_network(df_regime)
    print("\n" + "=" * 90)
    print("Pipeline completata. Risultati in *.csv, grafici in *.png.")
    print("=" * 90)


if __name__ == "__main__":
    main()
