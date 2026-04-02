import numpy as np
from scipy.stats import iqr

c1 = np.array([5, 4, 4, 3, 4, 3, 3, 40, 2, 3])
c2 = np.array([5, 4, 4, 3, 4, 3, 3, 4, 2, 3])

print("Data: ", "C1 ", "C2")
print("Mean:", c1.mean(), c2.mean())
print("Std:", c1.std(), c2.std())
print("Median:", np.median(c1), np.median(c2))
print("Q1: ",np.quantile(c1, 0.25), np.quantile(c2,0.25))
print("Q3: ",np.quantile(c1,0.75), np.quantile(c2, 0.75))
print("IQR: ",iqr(c1), iqr(c2))
