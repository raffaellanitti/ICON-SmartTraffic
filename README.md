# SmartTraffic

Progetto per l'esame di Ingegneria della Conoscenza (Universita' di Bari).
Predizione del livello di congestione del traffico integrando Background
Knowledge derivata da ragionamento logico automatico (Prolog) e
probabilistico (rete bayesiana) in una pipeline di apprendimento
supervisionato.

## Struttura

- `src/` — codice Python
  - `main.py` — orchestratore, esegue l'intera pipeline in sequenza
  - `trafficProlog.py` — pulizia dataset + interfaccia con la KB Prolog
  - `unsupervisedLearning.py` — clustering esplorativo (K-Means, silhouette)
  - `supervisedLearning.py` — nested cross-validation, confronto BASE vs BASE+KB
  - `extraAnalysis.py` — curve di apprendimento e feature importance
  - `bayesianNetwork.py` — rete bayesiana con structure learning
- `kb/kb.pl` — Knowledge Base Prolog (fatti, regole a soglia, regola ricorsiva, regola composta)
- `data/raw/Metro_Interstate_Traffic_Volume.csv` — dataset grezzo (UCI)
- `data/processed/` — dataset intermedi e fatti Prolog generati a runtime
- `results/figures/`, `results/tables/` — grafici e tabelle prodotti dalla pipeline
- `docs/Documentazione_Progetto_SmartTraffic-KB.docx` — documentazione completa (25 pagine)

## Installazione

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Richiede SWI-Prolog installato:
```bash
brew install swi-prolog        # macOS
sudo apt-get install swi-prolog  # Linux
```

## Esecuzione

Da lanciare sempre dalla radice del progetto (`ICON-SmartTraffic/`), cosi' i path
relativi a `data/`, `kb/` e `results/` si risolvono correttamente:

```bash
python3 src/main.py
```

Ogni modulo resta eseguibile anche singolarmente (es. `python3 src/trafficProlog.py`),
sempre dalla radice del progetto.

## Note

I file generati a runtime (`data/processed/facts.pl`,
`data/processed/traffic_clean.csv`, `data/processed/traffic_with_kb_features.csv`,
`data/processed/traffic_with_regime.csv`, le tabelle in `results/tables/`, i
grafici in `results/figures/`) sono gia' inclusi in questa consegna per
comodita', ma vengono rigenerati automaticamente eseguendo `src/main.py`.
