from src.drift import make_scores,drift_report,monitor_features
ref=make_scores(1000,0.5,0.12,seed=1)
print("Same distribution:",drift_report(ref,make_scores(1000,0.51,0.12,seed=2)))
print("Shifted distribution:",drift_report(ref,make_scores(1000,0.72,0.10,seed=3)))
print(monitor_features({"age_score":ref,"income_score":make_scores(1000,0.4,0.1,4)},{"age_score":make_scores(1000,0.52,0.12,5),"income_score":make_scores(1000,0.68,0.1,6)}))
