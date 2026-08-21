"""
supervisedLearning.py
Classificazione del livello di congestione (low/medium/high). Confronto
ablativo BASE vs BASE+KB (feature derivate dal ragionamento Prolog),
validato con nested cross-validation (outer: stima performance, inner:
tuning iperparametri via GridSearchCV).
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

BASE_FEATURES = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'hour', 'day_of_week', 'month', 'is_holiday'
]
KB_FEATURES = [
    'kb_rush_hour', 'kb_weekend', 'kb_bad_weather',
    'kb_congestion_streak', 'kb_network_critical_point'
    # 'weather_time_regime' (clustering) escluso: importanza <0.5% nei
    # modelli ad albero (vedi Cap. 7 della documentazione)
]


def get_model_configs():
    return {
        'LogisticRegression': {
            'pipeline': Pipeline([
                ('scaler', StandardScaler()),
                ('clf', LogisticRegression(max_iter=2000, random_state=42))
            ]),
            'params': {'clf__C': [0.1, 1, 10]}
        },
        'RandomForest': {
            'pipeline': Pipeline([('clf', RandomForestClassifier(random_state=42))]),
            'params': {
                'clf__n_estimators': [100, 200],
                'clf__max_depth': [8, 16, None]
            }
        },
        'GradientBoosting': {
            'pipeline': Pipeline([('clf', GradientBoostingClassifier(random_state=42))]),
            'params': {
                'clf__n_estimators': [100, 200],
                'clf__max_depth': [2, 3]
            }
        }
    }


def make_congestion_labels(volume_train, volume_apply):
    # Soglie (terzili) calcolate solo su volume_train, applicate anche
    # a volume_apply: evita leakage dal fold di test
    low_thr, high_thr = np.quantile(volume_train, [1/3, 2/3])
    bins = [-np.inf, low_thr, high_thr, np.inf]
    labels = ['low', 'medium', 'high']
    return pd.cut(volume_apply, bins=bins, labels=labels)


def nested_cv_ablation(df, n_outer=5, n_inner=5, random_state=42):
    outer_cv = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=random_state)
    inner_cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=random_state)
    configs = get_model_configs()

    # y provvisoria, solo per stratificare gli outer fold (le etichette
    # vere sono ricalcolate per fold)
    y_for_split = make_congestion_labels(df['traffic_volume'], df['traffic_volume'])

    rows = []
    for feature_set_name, feature_cols in [('BASE', BASE_FEATURES),
                                            ('BASE+KB', BASE_FEATURES + KB_FEATURES)]:
        X_full = df[feature_cols].copy()
        X_full['is_holiday'] = X_full['is_holiday'].astype(int)

        for model_name, cfg in configs.items():
            fold_metrics = {'accuracy': [], 'precision_macro': [],
                             'recall_macro': [], 'f1_macro': []}

            for fold_i, (train_idx, test_idx) in enumerate(outer_cv.split(X_full, y_for_split)):
                X_train, X_test = X_full.iloc[train_idx], X_full.iloc[test_idx]
                vol_train = df['traffic_volume'].iloc[train_idx]
                vol_test = df['traffic_volume'].iloc[test_idx]

                y_train = make_congestion_labels(vol_train, vol_train)
                y_test = make_congestion_labels(vol_train, vol_test)  # soglie DA train

                grid = GridSearchCV(cfg['pipeline'], cfg['params'], cv=inner_cv,
                                     scoring='f1_macro', n_jobs=-1)
                grid.fit(X_train, y_train)
                y_pred = grid.predict(X_test)

                fold_metrics['accuracy'].append(accuracy_score(y_test, y_pred))
                fold_metrics['precision_macro'].append(precision_score(y_test, y_pred, average='macro', zero_division=0))
                fold_metrics['recall_macro'].append(recall_score(y_test, y_pred, average='macro', zero_division=0))
                fold_metrics['f1_macro'].append(f1_score(y_test, y_pred, average='macro', zero_division=0))

                print(f"  [{feature_set_name}] {model_name} fold {fold_i+1}/{n_outer}: "
                      f"F1={fold_metrics['f1_macro'][-1]:.4f}")

            row = {'Feature set': feature_set_name, 'Modello': model_name}
            for metric, values in fold_metrics.items():
                row[f'{metric}_mean'] = np.mean(values)
                row[f'{metric}_std'] = np.std(values)
            rows.append(row)

    return pd.DataFrame(rows)


def plot_ablation_comparison(results_df, save_path='results/figures/02_ablation_comparison.png'):
    models = results_df['Modello'].unique()
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, feature_set in enumerate(['BASE', 'BASE+KB']):
        sub = results_df[results_df['Feature set'] == feature_set].set_index('Modello').loc[models]
        means = sub['f1_macro_mean'].values
        stds = sub['f1_macro_std'].values
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, means, width, yerr=stds, capsize=5,
                      label=feature_set, edgecolor='black', alpha=0.85)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{m:.3f}', ha='center', fontsize=9, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel('F1 macro (media +/- dev. standard, nested CV)')
    ax.set_title('Confronto BASE vs BASE+KB\n(5 outer fold x 3 inner fold, feature derivate da ragionamento Prolog)')
    ax.legend()
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Salvato: {save_path}")


if __name__ == "__main__":
    df = pd.read_csv('data/processed/traffic_with_regime.csv', parse_dates=['date_time'])

    # Sottocampionamento stratificato per anno, per contenere i tempi
    # della nested CV (5 outer x 3 inner x 3 modelli x 2 feature set)
    N_SAMPLE = 7000
    if len(df) > N_SAMPLE:
        df = df.groupby(df['date_time'].dt.year, group_keys=False).apply(
            lambda g: g.sample(frac=N_SAMPLE / len(df), random_state=42)
        ).reset_index(drop=True)
        print(f"Sottocampionato a {len(df)} righe (stratificato per anno)\n")

    print("Nested CV (5 outer x 3 inner fold) - confronto BASE vs BASE+KB\n")
    results = nested_cv_ablation(df, n_outer=5, n_inner=3)

    results.to_csv('results/tables/02_nested_cv_ablation.csv', index=False)
    print("\n" + "=" * 90)
    print(results[['Feature set', 'Modello', 'accuracy_mean', 'accuracy_std',
                    'f1_macro_mean', 'f1_macro_std']].to_string(index=False))
    print("\nSalvato: results/tables/02_nested_cv_ablation.csv")

    plot_ablation_comparison(results)
