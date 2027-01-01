"""Age-only leave-one-bird-out baseline for the turkey data (cubic polynomial of log-weight on age)."""
import csv, numpy as np
r = list(csv.DictReader(open("linked.csv")))
a = np.array([float(x["age"]) for x in r]); w = np.array([float(x["BW"]) for x in r]); b = np.array([x["animal_id"] for x in r])
mape = lambda y, p: np.mean(np.abs(p - y) / y) * 100
P = np.zeros(len(r))
for i in sorted(set(b)):
    te = b == i
    P[te] = np.exp(np.polyval(np.polyfit(a[~te], np.log(w[~te]), 3), a[te]))
keep = [i for i in set(b) if a[b == i].max() >= 130]
print("all birds %.2f; %d birds kept to the end %.2f" % (mape(w, P), len(keep), mape(w[np.isin(b, keep)], P[np.isin(b, keep)])))
