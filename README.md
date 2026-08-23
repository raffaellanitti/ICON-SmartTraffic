# SmartTraffic

Progetto per l'esame di Ingegneria della Conoscenza (Università di Bari, A.A. 2025-2026 - Prof. Nicola Fanizzi).

Sistema per la predizione del livello di congestione del traffico (basso/medio/alto) sulla Interstate 94 westbound tramite integrazione di Background Knowledge logica (Prolog) e probabilistica (Rete Bayesiana) in pipeline di apprendimento supervisionato con validazione via nested cross-validation.

## Struttura del repository

- `src/`
  - `main.py` - Pipeline completa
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