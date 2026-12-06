"""
Generate a SIMULATED milk-quality dataset for the 8 sensor parameters used in
Project Review II: pH, Temperature, TDS, EC, Turbidity, Density, Fat, SNF.

NOTE: This is simulated data built from typical published ranges for cow milk
and the known effect of common adulterants / spoilage. It lets the full
pipeline be built and demonstrated BEFORE real sensor data exists.
Replace data/milk_data.csv with real readings when collected (same columns).
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
N = 3000
CLASSES = ["pure", "water", "urea", "detergent", "sugar_starch", "spoiled"]
P = [0.40, 0.14, 0.10, 0.10, 0.10, 0.16]

def base(n):
    ph   = rng.normal(6.70, 0.07, n)
    temp = rng.normal(8, 3.5, n).clip(2, 20)           # chilled sample
    ec   = rng.normal(4.8, 0.30, n)                    # mS/cm
    fat  = rng.normal(4.0, 0.35, n).clip(3.0, 5.2)
    snf  = rng.normal(8.7, 0.25, n)
    den  = rng.normal(1.0295, 0.0013, n)               # g/mL
    turb = rng.normal(2400, 160, n)                    # NTU (sensor units)
    tds  = ec * 500 + rng.normal(0, 60, n)             # ppm (TDS ~ 0.5 x EC in uS)
    return dict(pH=ph, Temperature=temp, TDS=tds, EC=ec, Turbidity=turb,
                Density=den, Fat=fat, SNF=snf)

rows, n = [], N
labels = rng.choice(CLASSES, size=n, p=P)
b = base(n)
df = pd.DataFrame(b); df["adulterant"] = labels

for i, lab in enumerate(labels):
    if lab == "water":
        f = rng.uniform(0.70, 0.93)                     # fraction of real milk left
        for c in ["Fat", "SNF", "EC", "TDS", "Turbidity"]:
            df.loc[i, c] *= f
        df.loc[i, "Density"] = 1 + (df.loc[i, "Density"] - 1) * f
    elif lab == "urea":
        df.loc[i, "pH"] += rng.uniform(0.2, 0.6)
        df.loc[i, "EC"] += rng.uniform(0.2, 0.7); df.loc[i, "TDS"] += rng.uniform(150, 400)
        df.loc[i, "SNF"] += rng.uniform(0.2, 0.6)
    elif lab == "detergent":
        df.loc[i, "pH"] += rng.uniform(0.5, 1.2)
        df.loc[i, "EC"] += rng.uniform(0.3, 0.9); df.loc[i, "TDS"] += rng.uniform(200, 450)
        df.loc[i, "Turbidity"] -= rng.uniform(150, 500)
    elif lab == "sugar_starch":
        df.loc[i, "Density"] += rng.uniform(0.0020, 0.0055)
        df.loc[i, "SNF"] += rng.uniform(0.5, 1.5)
        df.loc[i, "Turbidity"] += rng.uniform(100, 450)
        df.loc[i, "EC"] -= rng.uniform(0.1, 0.4); df.loc[i, "TDS"] -= rng.uniform(50, 200)
    elif lab == "spoiled":
        df.loc[i, "pH"] -= rng.uniform(0.35, 1.0)       # lactic acid
        df.loc[i, "Temperature"] = rng.uniform(18, 34)
        df.loc[i, "EC"] += rng.uniform(0.1, 0.6); df.loc[i, "TDS"] += rng.uniform(50, 300)
        df.loc[i, "Turbidity"] += rng.uniform(50, 300)

# --- quality grade from a latent quality score + label noise -------------
def penalty(r):
    p = 0
    p += min(abs(r.pH - 6.7) / 0.5, 1.5) * 25
    p += max(r.Temperature - 10, 0) / 15 * 15
    p += max(3.5 - r.Fat, 0) / 1.0 * 15
    p += max(8.3 - r.SNF, 0) / 0.8 * 15 + max(r.SNF - 9.2, 0) / 0.8 * 10
    p += abs(r.Density - 1.0295) / 0.004 * 15
    p += abs(r.EC - 4.8) / 1.0 * 10
    p += abs(r.Turbidity - 2400) / 800 * 10
    return p
pen = df.apply(penalty, axis=1) + rng.normal(0, 4, n)
df["Grade"] = np.where(pen < 18, "High", np.where(pen < 42, "Medium", "Low"))
df["Adulterated"] = (df.adulterant.isin(["water","urea","detergent","sugar_starch"])).astype(int)
df = df.round({"pH":2,"Temperature":1,"TDS":0,"EC":2,"Turbidity":0,"Density":4,"Fat":2,"SNF":2})
df.to_csv("data/milk_data.csv", index=False)
print(df.shape); print(df.Grade.value_counts()); print(df.adulterant.value_counts())
