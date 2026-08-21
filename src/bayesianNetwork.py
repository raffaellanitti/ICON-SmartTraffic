"""
bayesianNetwork.py
Rete bayesiana con struttura appresa dai dati (HillClimbSearch + BIC),
parametri stimati con MLE, valutata con k-fold CV e usata per inferenza
probabilistica su scenari di evidenza.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from pgmpy.estimators import HillClimbSearch, BIC, MaximumLikelihoodEstimator
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.inference import VariableElimination
import warnings
warnings.filterwarnings('ignore')


def discretize(df):
    """Discretizzazione delle variabili continue/orarie in categorie,
    necessaria per una rete bayesiana discreta."""
    d = pd.DataFrame()

    def hour_bucket(h):
        if 0 <= h < 6: return 'notte'
        if 6 <= h < 10: return 'mattina_punta'
        if 10 <= h < 16: return 'giorno'
        if 16 <= h < 20: return 'sera_punta'
        return 'sera'

    d['hour_bucket'] = df['hour'].apply(hour_bucket)
    d['weekend'] = df['day_of_week'].apply(lambda x: 'si' if x >= 5 else 'no')
    d['bad_weather'] = df['kb_bad_weather'].map({1: 'si', 0: 'no'})
    d['holiday'] = df['is_holiday'].map({True: 'si', False: 'no'})

    low_thr, high_thr = df['traffic_volume'].quantile([1/3, 2/3])
    d['congestion_level'] = pd.cut(
        df['traffic_volume'], bins=[-np.inf, low_thr, high_thr, np.inf],
        labels=['low', 'medium', 'high']
    ).astype(str)

    return d


def learn_structure_and_fit(train_df):
    hc = HillClimbSearch(train_df)
    best_structure = hc.estimate(scoring_method=BIC(train_df), max_indegree=3,
                                  max_iter=200, show_progress=False)

    model = DiscreteBayesianNetwork(best_structure.edges())
    # Assicura che tutti i nodi (anche isolati) siano presenti
    for node in train_df.columns:
        if node not in model.nodes():
            model.add_node(node)
    model.fit(train_df)
    return model


def evaluate_cv(d, n_splits=5, random_state=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    accs, f1s = [], []
    learned_edges_per_fold = []

    for fold_i, (train_idx, test_idx) in enumerate(skf.split(d, d['congestion_level'])):
        train_df = d.iloc[train_idx].reset_index(drop=True)
        test_df = d.iloc[test_idx].reset_index(drop=True)

        model = learn_structure_and_fit(train_df)
        learned_edges_per_fold.append(list(model.edges()))
        infer = VariableElimination(model)

        evidence_cols = [c for c in d.columns if c != 'congestion_level']
        preds = []
        for _, row in test_df.iterrows():
            evidence = {c: row[c] for c in evidence_cols if c in model.nodes()}
            try:
                q = infer.map_query(variables=['congestion_level'], evidence=evidence,
                                     show_progress=False)
                preds.append(q['congestion_level'])
            except Exception:
                preds.append(train_df['congestion_level'].mode()[0])  # fallback

        acc = accuracy_score(test_df['congestion_level'], preds)
        f1 = f1_score(test_df['congestion_level'], preds, average='macro', zero_division=0)
        accs.append(acc)
        f1s.append(f1)
        print(f"  Fold {fold_i+1}/{n_splits}: accuracy={acc:.4f}, F1 macro={f1:.4f}, "
              f"archi appresi={len(model.edges())}")

    return accs, f1s, learned_edges_per_fold


if __name__ == "__main__":
    df = pd.read_csv('data/processed/traffic_with_regime.csv')

    # Sottocampionamento per contenere i tempi dello structure learning
    N_SAMPLE = 5000
    if len(df) > N_SAMPLE:
        df = df.sample(n=N_SAMPLE, random_state=42).reset_index(drop=True)
        print(f"Sottocampionato a {len(df)} righe per la rete bayesiana\n")

    d = discretize(df)
    print("Variabili discretizzate:")
    print(d.head())
    print()

    print("Cross-validation (5 fold) con structure learning ad ogni fold:\n")
    accs, f1s, edges_per_fold = evaluate_cv(d)

    print("\n" + "=" * 60)
    print(f"Accuracy: {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print(f"F1 macro: {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

    print("\nStruttura appresa (esempio, primo fold):")
    for edge in edges_per_fold[0]:
        print(f"  {edge[0]} -> {edge[1]}")

    # Query dimostrativa su un modello addestrato sull'intero dataset
    print("\nAddestramento rete finale su tutto il dataset per query dimostrativa...")
    final_model = learn_structure_and_fit(d)
    infer = VariableElimination(final_model)
    scenario = {'hour_bucket': 'sera_punta', 'weekend': 'no', 'bad_weather': 'si'}
    scenario = {k: v for k, v in scenario.items() if k in final_model.nodes()}
    result = infer.query(variables=['congestion_level'], evidence=scenario, show_progress=False)
    print(f"\nP(congestion_level | {scenario}):")
    print(result)

    results_df = pd.DataFrame({
        'fold': range(1, len(accs) + 1),
        'accuracy': accs,
        'f1_macro': f1s
    })
    results_df.to_csv('results/tables/03_bayesian_network_cv.csv', index=False)
    print("\nSalvato: results/tables/03_bayesian_network_cv.csv")
