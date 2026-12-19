"""ML model monitoring: PSI, KS statistic, mean shift, drift alerts."""
import math,random
def make_scores(n=1000,mean=0.5,std=0.12,seed=1):
    rng=random.Random(seed); return [min(1,max(0,rng.gauss(mean,std))) for _ in range(n)]
def psi(expected,actual,bins=10):
    lo,hi=0.0,1.0; width=(hi-lo)/bins; total=0.0
    for i in range(bins):
        a,b=lo+i*width,lo+(i+1)*width
        e=max(sum(1 for v in expected if a<=v<b or (i==bins-1 and v==b))/len(expected),1e-4)
        ac=max(sum(1 for v in actual if a<=v<b or (i==bins-1 and v==b))/len(actual),1e-4)
        total+=(ac-e)*math.log(ac/e)
    return round(total,4)
def ks_statistic(a,b):
    vals=sorted(set(a+b)); return round(max(abs(sum(1 for v in a if v<=x)/len(a)-sum(1 for v in b if v<=x)/len(b)) for x in vals),4)
def mean(xs): return sum(xs)/len(xs)
def drift_report(reference,current):
    p=psi(reference,current); ks=ks_statistic(reference,current); shift=round(mean(current)-mean(reference),4)
    status="drift" if p>=0.25 or ks>=0.2 else "warning" if p>=0.1 or ks>=0.1 else "stable"
    return {"psi":p,"ks":ks,"mean_reference":round(mean(reference),4),"mean_current":round(mean(current),4),"mean_shift":shift,"status":status,"action":{"stable":"no action","warning":"investigate features and data quality","drift":"alert owners, consider retraining/rollback"}[status]}
def monitor_features(reference,current):
    return {name:drift_report(reference[name],current[name]) for name in reference}
