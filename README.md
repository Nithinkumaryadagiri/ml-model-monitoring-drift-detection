# ML Model Monitoring & Drift Detection
Learning project (synthetic data): detect when production data/model scores drift from training, core MLOps skill companies ask for.
## Run
```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```
No dependencies, Python 3.10+ standard library only.
## What it does
- Population Stability Index (PSI), Kolmogorov-Smirnov (KS) statistic, mean shift
- Status thresholds: stable / warning / drift with recommended action; per-feature monitoring
## Learning notes
- PSI rules of thumb: <0.1 stable, 0.1-0.25 warning, >0.25 significant drift. KS = max gap between cumulative distributions.
- Monitor inputs (data drift), predictions (prediction drift) and, when labels arrive, performance decay. Drift does not always mean accuracy dropped, investigate first.
- Production: schedule checks (Airflow), store metrics, alert Slack/email, dashboard in Grafana, retraining pipeline with approval.
## Structure
`src/drift.py` · `demo.py` · `tests/test_drift.py`
