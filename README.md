# SmartTraffic

Progetto per l'esame di Ingegneria della Conoscenza (Università di Bari, A.A. 2025-2026 - Prof. Nicola Fanizzi).

Sistema per la predizione del livello di congestione del traffico (basso/medio/alto) sulla Interstate 94 westbound tramite integrazione di Background Knowledge logica (Prolog) e probabilistica (Rete Bayesiana) in pipeline di apprendimento supervisionato con validazione via nested cross-validation.

## Struttura del repository

- `src/`
  - `main.py` - Pipeline principale (preprocessing, KB, clustering, nested CV, rete bayesiana)
  - `trafficProlog.py` - Preprocessing e interfacciamento con SWI-Prolog
  - `unsupervisedLearning.py` - Clustering esplorativo (K-Means, silhouette)
  - `supervisedLearning.py` - Nested cross-validation (confronto BASE vs BASE+KB)
  - `extraAnalysis.py` - Curve di apprendimento e feature importance
  - `bayesianNetwork.py` - Rete bayesiana con structure learning
- `kb/kb.pl` - Knowledge Base Prolog
- `data/raw/Metro_Interstate_Traffic_Volume.csv` - Dataset grezzo (UCI)
- `docs/` - Documentazione di progetto

## Output generati (`.gitignore`)

L'esecuzione della pipeline popola automaticamente:
- `data/processed/` - Dataset preprocessati e file fatti Prolog
- `results/figures/` - Grafici generati
- `results/tables/` - Report e metriche in formato CSV

## Requisiti e installazione

Richiede SWI-Prolog installato nel sistema:

```bash
sudo apt-get install swi-prolog     # Linux
brew install swi-prolog             # macOS
```

Dipendenze Python:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Esecuzione

Lanciare sempre dalla radice del progetto, così i path relativi a `data/`, `kb/` e `results/` si risolvono correttamente.

Pipeline principale (preprocessing + KB Prolog, clustering, nested CV supervisionata, rete bayesiana):

```bash
python3 src/main.py
```

Analisi aggiuntive (curve di apprendimento e feature importance sui modelli finali), da eseguire dopo la pipeline principale:

```bash
python3 src/extraAnalysis.py
```

Ogni modulo in `src/` è anche eseguibile singolarmente per rieseguire un solo step (es. `python3 src/trafficProlog.py`), sempre dalla radice del progetto.