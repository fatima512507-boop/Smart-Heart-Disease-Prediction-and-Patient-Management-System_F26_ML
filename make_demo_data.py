"""Create a synthetic dataset for testing the project workflow only."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
age = rng.integers(30, 70, n)
male = rng.integers(0, 2, n)
smoker = rng.integers(0, 2, n)
cigs = np.where(smoker == 1, rng.integers(1, 31, n), 0)
sysbp = np.clip(rng.normal(125 + (age-50)*0.45, 16, n), 85, 210)
totchol = np.clip(rng.normal(loc=225, scale=38, size=n), 120, 380)
bmi = np.clip(rng.normal(27, 4.5, n), 16, 45)
glucose = np.clip(rng.normal(95, 22, n), 55, 220)
logit = -5.0 + 0.055*(age-40) + 0.55*male + 0.65*smoker + 0.012*(sysbp-120) + 0.008*(totchol-200) + 0.035*(glucose-90)
prob = 1/(1+np.exp(-logit))
y = rng.binomial(1, prob)
df = pd.DataFrame({
    'male': male, 'age': age, 'education': rng.integers(1,5,n),
    'currentSmoker': smoker, 'cigsPerDay': cigs,
    'BPMeds': rng.binomial(1,0.08,n), 'prevalentStroke': rng.binomial(1,0.01,n),
    'prevalentHyp': (sysbp > 140).astype(int), 'diabetes': rng.binomial(1,0.08,n),
    'totChol': totchol.round(1), 'sysBP': sysbp.round(1),
    'diaBP': np.clip(rng.normal(80,10,n),50,130).round(1),
    'BMI': bmi.round(1), 'heartRate': rng.normal(75,11,n).clip(45,125).round(0),
    'glucose': glucose.round(0), 'TenYearCHD': y
})
# A few missing values to demonstrate imputation.
for col in ['education','totChol','BMI','glucose']:
    df.loc[rng.choice(n, size=8, replace=False), col] = np.nan
out = Path(__file__).parent / 'data' / 'demo_heart.csv'
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f'Created {out} (synthetic demo data only).')
