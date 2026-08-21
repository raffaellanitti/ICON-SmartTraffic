"""
trafficProlog.py
Pulizia del dataset Metro Interstate Traffic Volume (UCI) e interfaccia
con la Knowledge Base Prolog (kb.pl): scrittura fatti, query di
ragionamento (SWI-Prolog via pyswip), derivazione feature dalla KB.
"""
import pandas as pd
import numpy as np
from pyswip import Prolog


def load_and_clean(filepath='data/raw/Metro_Interstate_Traffic_Volume.csv'):
    df = pd.read_csv(filepath, parse_dates=['date_time'])

    n0 = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset='date_time', keep='first')
    df = df.sort_values('date_time').reset_index(drop=True)
    print(f"Righe: {n0} -> {len(df)} dopo rimozione duplicati")

    # Espande 'holiday' a tutto il giorno (marcato solo a ora 00 nel dataset)
    df['date_only'] = df['date_time'].dt.date
    holiday_days = set(df.loc[df['holiday'].notna(), 'date_only'])
    df['is_holiday'] = df['date_only'].isin(holiday_days)
    df = df.drop(columns=['date_only'])

    # Outlier di inserimento in rain_1h (fisicamente impossibili), troncati
    n_outliers = (df['rain_1h'] > 300).sum()
    df['rain_1h'] = df['rain_1h'].clip(upper=300)
    print(f"Outlier rain_1h > 300mm/h corretti: {n_outliers}")

    # Feature temporali
    df['hour'] = df['date_time'].dt.hour
    df['day_of_week'] = df['date_time'].dt.dayofweek  # 0=Monday
    df['month'] = df['date_time'].dt.month
    df['year'] = df['date_time'].dt.year

    # ID progressivo ordinato temporalmente (usato dalle regole ricorsive della KB)
    df = df.reset_index(drop=True)
    df['id'] = df.index

    return df


def save_processed(df, filepath='data/processed/traffic_clean.csv'):
    df.to_csv(filepath, index=False)
    print(f"Salvato: {filepath} ({df.shape[0]} righe, {df.shape[1]} colonne)")


def compute_congestion_threshold(df, quantile=0.66):
    # Soglia di dominio per la KB, distinta dalle soglie del target
    # (ricalcolate per fold in fase di valutazione supervisionata)
    return df['traffic_volume'].quantile(quantile)


def write_facts_file(df, path='data/processed/facts.pl'):
    # Scrive i fatti su file e li carica con consult(): piu' veloce di
    # migliaia di assertz() individuali via pyswip
    prev_volume = df['traffic_volume'].shift(1).fillna(0).values
    with open(path, 'w') as f:
        for i in range(len(df)):
            row = df.iloc[i]
            is_hol = 1 if row['is_holiday'] else 0
            f.write(
                f"traffic({row['id']}, {row['hour']}, {row['day_of_week']}, "
                f"{is_hol}, {row['rain_1h']:.2f}, {row['snow_1h']:.2f}, "
                f"{prev_volume[i]:.1f}).\n"
            )
    return path


def derive_kb_features(df, kb_path='kb/kb.pl'):
    prolog = Prolog()
    prolog.consult(kb_path)

    threshold = compute_congestion_threshold(df)
    prolog.assertz(f"congestion_threshold({threshold:.2f})")
    print(f"Soglia di congestione (KB): {threshold:.1f} veicoli/h")

    print("Scrittura e caricamento fatti Prolog...")
    facts_path = write_facts_file(df)
    prolog.consult(facts_path)

    print("Esecuzione query di ragionamento...")

    def query_bool_set(predicate):
        results = list(prolog.query(f"{predicate}(X)"))
        return set(r['X'] for r in results)

    rush_ids = query_bool_set('rush_hour')
    weekend_ids = query_bool_set('weekend')
    bad_weather_ids = query_bool_set('bad_weather')
    critical_ids = query_bool_set('network_critical_point')
    favorable_ids = query_bool_set('favorable_situation')

    streak_results = list(prolog.query(
        "traffic(ID,_,_,_,_,_,_), congestion_streak(ID, N)"
    ))
    streak_map = {r['ID']: r['N'] for r in streak_results}

    df = df.copy()
    df['kb_rush_hour'] = df['id'].isin(rush_ids).astype(int)
    df['kb_weekend'] = df['id'].isin(weekend_ids).astype(int)
    df['kb_bad_weather'] = df['id'].isin(bad_weather_ids).astype(int)
    df['kb_congestion_streak'] = df['id'].map(streak_map).fillna(0).astype(int)
    df['kb_network_critical_point'] = df['id'].isin(critical_ids).astype(int)
    df['kb_favorable_situation'] = df['id'].isin(favorable_ids).astype(int)

    print("\nDistribuzione feature derivate dalla KB:")
    for c in ['kb_rush_hour', 'kb_weekend', 'kb_bad_weather',
              'kb_network_critical_point', 'kb_favorable_situation']:
        print(f"  {c}: {df[c].mean()*100:.1f}% dei record")
    print(f"  kb_congestion_streak: media={df['kb_congestion_streak'].mean():.2f}, "
          f"max={df['kb_congestion_streak'].max()}")

    return df


if __name__ == "__main__":
    df = load_and_clean()
    print(df[['date_time', 'hour', 'day_of_week', 'is_holiday', 'traffic_volume']].head())
    print("\nStatistiche traffic_volume:")
    print(df['traffic_volume'].describe())
    save_processed(df)

    df_kb = derive_kb_features(df)
    df_kb.to_csv('data/processed/traffic_with_kb_features.csv', index=False)
    print("\nSalvato: data/processed/traffic_with_kb_features.csv")
