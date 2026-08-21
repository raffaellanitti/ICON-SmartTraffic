"""
extraAnalysis.py
Curve di apprendimento e feature importance (RandomForest, GradientBoosting,
BASE+KB) sui modelli finali della pipeline.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

BASE_FEATURES = [
    'temp', 'rain_1h', 'snow_1h', 'clouds_all',
    'hour', 'day_of_week', 'month', 'is_holiday'
]
KB_FEATURES = [
    'kb_rush_hour', 'kb_weekend', 'kb_bad_weather',
    'kb_congestion_streak', 'kb_network_critical_point'
]


def prepare_data(n_sample=7000, random_state=42):
    df = pd.read_csv('data/processed/traffic_with_regime.csv', parse_dates=['date_time'])
    if len(df) > n_sample:
        df = df.groupby(df['date_time'].dt.year, group_keys=False).apply(
            lambda g: g.sample(frac=n_sample / len(df), random_state=random_state)
        ).reset_index(drop=True)

    feature_cols = BASE_FEATURES + KB_FEATURES
    X = df[feature_cols].copy()
    X['is_holiday'] = X['is_holiday'].astype(int)

    low_thr, high_thr = np.quantile(df['traffic_volume'], [1/3, 2/3])
    y = pd.cut(df['traffic_volume'], bins=[-np.inf, low_thr, high_thr, np.inf],
               labels=['low', 'medium', 'high'])
    return X, y


def plot_learning_curves(X, y, random_state=42):
    models = {
        'LogisticRegression': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(C=10, max_iter=2000, random_state=random_state))
        ]),
        'RandomForest': RandomForestClassifier(
            n_estimators=200, max_depth=16, random_state=random_state),
        'GradientBoosting': GradientBoostingClassifier(
            n_estimators=200, max_depth=3, random_state=random_state)
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    for ax, (name, model) in zip(axes, models.items()):
        train_sizes, train_scores, test_scores = learning_curve(
            model, X, y, cv=cv, scoring='f1_macro', n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 6), random_state=random_state
        )
        train_err = 1 - train_scores.mean(axis=1)
        test_err = 1 - test_scores.mean(axis=1)

        ax.plot(train_sizes, train_err, 'o-', color='green', label='Train error')
        ax.plot(train_sizes, test_err, 'o-', color='red', label='Test error (CV)')
        ax.set_title(f'Learning Curve - {name}')
        ax.set_xlabel('Numero di esempi di training')
        ax.set_ylabel('Errore (1 - F1 macro)')
        ax.legend()
        ax.grid(alpha=0.3)
        print(f"{name}: train_err finale={train_err[-1]:.4f}, "
              f"test_err finale={test_err[-1]:.4f}, "
              f"gap={test_err[-1]-train_err[-1]:.4f}")

    plt.tight_layout()
    plt.savefig('results/figures/04_learning_curves.png', dpi=200)
    plt.close()
    print("Salvato: results/figures/04_learning_curves.png")


def plot_feature_importance(X, y, random_state=42):
    rf = RandomForestClassifier(n_estimators=200, max_depth=16, random_state=random_state)
    rf.fit(X, y)
    gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=random_state)
    gb.fit(X, y)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (name, model) in zip(axes, [('RandomForest', rf), ('GradientBoosting', gb)]):
        importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
        colors = ['#d62728' if 'kb_' in f else '#1f77b4' for f in importances.index]
        ax.barh(importances.index, importances.values, color=colors)
        ax.set_title(f'Feature Importance - {name} (BASE+KB)')
        ax.set_xlabel('Importanza relativa')
        print(f"\n{name} - importanza feature (ordine crescente):")
        print(importances)

    plt.tight_layout()
    plt.savefig('results/figures/05_feature_importance.png', dpi=200)
    plt.close()
    print("\nSalvato: results/figures/05_feature_importance.png")


if __name__ == "__main__":
    X, y = prepare_data()
    print(f"Dataset: {len(X)} righe, {X.shape[1]} feature (BASE+KB)\n")

    print("=== Curve di apprendimento ===")
    plot_learning_curves(X, y)

    print("\n=== Feature importance ===")
    plot_feature_importance(X, y)
