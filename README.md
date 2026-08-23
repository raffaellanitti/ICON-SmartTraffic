# SmartTraffic

Progetto per l'esame di Ingegneria della Conoscenza (Universita' di Bari,
A.A. 2025-2026 - Prof. Nicola Fanizzi).

Predizione del livello di congestione del traffico (basso/medio/alto)
sulla Interstate 94 westbound, integrando Background Knowledge derivata da
ragionamento logico automatico (Prolog) e probabilistico (rete bayesiana)
in una pipeline di apprendimento supervisionato. Il contributo della
conoscenza derivata dal ragionamento e' misurato con un confronto ablativo
BASE vs BASE+KB validato in nested cross-validation.

## Struttura

- `src/` - codice Python
  - `main.py` - orchestratore, esegue l'intera pipeline in sequenza
  - `trafficProlog.py` - pulizia dataset + interfaccia con la KB Prolog
  - `unsupervisedLearning.py` - clustering esplorativo (K-Means, silhouette)
  - `supervisedLearning.py` - nested cross-validation, confronto BASE vs BASE+KB
  - `extraAnalysis.py` - curve di apprendimento e feature importance
  - `bayesianNetwork.py` - rete bayesiana con structure learning
- `kb/kb.pl` - Knowledge Base Prolog (fatti, regole a soglia, regola ricorsiva, regola composta)
- `data/raw/Metro_Interstate_Traffic_Volume.csv` - dataset grezzo (UCI), versionato
- `docs/Documentazione_SmartTraffic-KB.docx` - documentazione completa di progetto

## File generati a runtime (non versionati)

I seguenti file/cartelle sono prodotti eseguendo `python3 src/main.py` e
NON sono inclusi nel repository (si veda `.gitignore`), perche' interamente
rigenerabili dal codice a partire dal dataset grezzo:

- `data/processed/` - dataset intermedi (`traffic_clean.csv`,
  `traffic_with_kb_features.csv`, `traffic_with_regime.csv`) e fatti Prolog
  (`facts.pl`)
- `results/figures/` - grafici (silhouette, confronto ablativo, curve di
  apprendimento, feature importance)
- `results/tables/` - tabelle CSV con i risultati numerici (profili dei
  cluster, nested CV, rete bayesiana)

## Installazione

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Richiede SWI-Prolog installato:

```bash
sudo apt-get install swi-prolog     # Linux
brew install swi-prolog             # macOS
```

## Esecuzione

Da lanciare sempre dalla radice del progetto (`ICON-SmartTraffic/`), cosi' i
path relativi a `data/`, `kb/` e `results/` si risolvono correttamente:

```bash
python3 src/main.py
```

Ogni modulo resta eseguibile anche singolarmente (es.
`python3 src/trafficProlog.py`), sempre dalla radice del progetto.