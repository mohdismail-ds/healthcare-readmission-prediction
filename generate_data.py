"""
Generates the SYNTHETIC hospital readmission dataset used in the notebook.

Run:     python generate_data.py
Output:  data/hospital_readmission_synthetic_200k.csv.gz  (200,000 rows, 34 columns)

All patients are artificial. No real patient data is used.
Risk patterns (comorbidity, prior admissions, follow-up, adherence, etc.) are built in,
so the target `readmitted_30d` (about 15.5% positive) depends on realistic factors plus noise.
"""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 200_000


def choice(opts, p, size=N):
    return rng.choice(opts, size=size, p=p)


age = np.clip(rng.normal(63, 16, N), 18, 95).round().astype(int)
gender = choice(["Male", "Female", "Other"], [0.48, 0.515, 0.005])
bmi = np.clip(rng.normal(28.5, 6, N), 15, 55).round(1)

p_smoke_cur = np.where(age < 60, 0.20, 0.12)
u = rng.random(N)
smoking = np.where(u < p_smoke_cur, "Current", np.where(u < p_smoke_cur + 0.28, "Former", "Never"))

# insurance depends on age
u = rng.random(N)
insurance = np.where(age >= 65,
    np.where(u < 0.80, "Medicare", np.where(u < 0.92, "Private", np.where(u < 0.97, "Medicaid", "Self-pay"))),
    np.where(u < 0.50, "Private", np.where(u < 0.78, "Medicaid", np.where(u < 0.90, "Self-pay", "Medicare"))))

admission_type = choice(["Emergency", "Urgent", "Elective"], [0.58, 0.22, 0.20])
admission_source = np.where(admission_type == "Emergency",
    choice(["Emergency Room", "Transfer", "Referral"], [0.80, 0.12, 0.08]),
    choice(["Referral", "Emergency Room", "Transfer"], [0.75, 0.15, 0.10]))

dx_list = ["Heart Failure", "COPD", "Pneumonia", "Diabetes Complications", "Hypertension",
           "Chronic Kidney Disease", "Sepsis", "Stroke", "Fracture", "Other"]
dx_p = np.array([0.12, 0.10, 0.11, 0.10, 0.08, 0.07, 0.07, 0.06, 0.07, 0.22])
primary_dx = choice(dx_list, dx_p / dx_p.sum())

agez = (age - 63) / 16


def flag(base, agecoef, extra=None):
    logit = np.log(base / (1 - base)) + agecoef * agez
    if extra is not None:
        logit = logit + extra
    return (rng.random(N) < 1 / (1 + np.exp(-logit))).astype(int)


bmiz = (bmi - 28.5) / 6
has_diabetes = flag(0.22, 0.5, 0.35 * bmiz + 2.5 * (primary_dx == "Diabetes Complications"))
has_htn = flag(0.45, 0.8, 0.3 * bmiz + 2.5 * (primary_dx == "Hypertension"))
has_hf = flag(0.12, 0.9, 3.5 * (primary_dx == "Heart Failure"))
has_ckd = flag(0.10, 0.9, 0.4 * has_diabetes + 3.0 * (primary_dx == "Chronic Kidney Disease"))
has_copd = flag(0.10, 0.6, 1.0 * (smoking == "Current") + 0.5 * (smoking == "Former") + 3.0 * (primary_dx == "COPD"))

charlson = (has_diabetes + has_hf + has_ckd * 2 + has_copd + (age >= 50).astype(int) + (age >= 60) + (age >= 70)
            + (age >= 80) + rng.poisson(0.3, N))
charlson = np.clip(charlson, 0, 12)

prior_adm = rng.poisson(np.exp(-1.4 + 0.25 * charlson), N).clip(0, 12)
prior_er = rng.poisson(np.exp(-1.2 + 0.15 * charlson + 0.2 * (insurance == "Self-pay") + 0.2 * (insurance == "Medicaid")), N).clip(0, 15)

los_mu = 3.0 + 1.5 * (admission_type == "Emergency") + 2.5 * (primary_dx == "Sepsis") + 1.5 * (primary_dx == "Stroke") \
         + 1.0 * (primary_dx == "Heart Failure") + 0.15 * charlson + 0.02 * (age - 63) - 1.0 * (admission_type == "Elective")
los = np.clip(rng.gamma(shape=3.0, scale=np.maximum(los_mu, 1.0) / 3.0, size=N).round(), 1, 45).astype(int)

num_proc = np.clip(rng.poisson(np.where(admission_type == "Elective", 2.2, 1.0) + 0.1 * los, N), 0, 10)
num_labs = np.clip((rng.normal(30, 10, N) + 2.2 * los + 1.5 * charlson).round(), 3, 140).astype(int)
num_meds = np.clip((rng.normal(8, 3, N) + 0.5 * charlson + 0.1 * los).round(), 1, 35).astype(int)

sbp = np.clip(rng.normal(122, 15, N) + 10 * has_htn + 0.25 * (age - 63) + 1.5 * bmiz, 80, 220).round().astype(int)
dbp = np.clip(sbp * 0.62 + rng.normal(0, 7, N), 45, 130).round().astype(int)
glucose = np.clip(rng.normal(100, 15, N) + 55 * has_diabetes + 25 * (primary_dx == "Sepsis") + rng.exponential(8, N), 55, 500).round().astype(int)
hba1c = np.clip(np.where(has_diabetes == 1, rng.normal(7.8, 1.5, N), rng.normal(5.4, 0.4, N)), 4.0, 14.0).round(1)
creat = np.clip(rng.lognormal(np.log(0.95), 0.22, N) + 1.2 * has_ckd * rng.random(N) + 0.004 * (age - 63).clip(0), 0.4, 9.0).round(2)
hemo = np.clip(rng.normal(13.2, 1.6, N) - 0.9 * has_ckd - 0.3 * (gender == "Female").astype(int) * -1 * -1 - 0.4 * (primary_dx == "Sepsis") - 0.02 * (age - 63).clip(0), 5.5, 18.5).round(1)
sodium = np.clip(rng.normal(139, 3.2, N) - 2.0 * has_hf * rng.random(N) - 2.5 * (primary_dx == "Sepsis") * rng.random(N), 110, 160).round().astype(int)

# discharge details
u = rng.random(N)
p_snf = np.clip(0.04 + 0.004 * (age - 50).clip(0) + 0.15 * (primary_dx.astype(object) == "Stroke") + 0.10 * (primary_dx.astype(object) == "Fracture"), 0, 0.6)
p_hh = 0.12 + 0.01 * charlson
p_rehab = 0.03 + 0.12 * (primary_dx.astype(object) == "Stroke")
p_ama = 0.015 + 0.01 * (smoking == "Current")
disp = np.where(u < p_ama, "Left Against Medical Advice",
       np.where(u < p_ama + p_snf, "Skilled Nursing Facility",
       np.where(u < p_ama + p_snf + p_rehab, "Rehab Facility",
       np.where(u < p_ama + p_snf + p_rehab + p_hh, "Home Health", "Home"))))

followup = (rng.random(N) < np.where(disp == "Left Against Medical Advice", 0.15, 0.70 + 0.10 * (insurance == "Private") - 0.15 * (insurance == "Self-pay"))).astype(int)
u = rng.random(N)
adh_low = 0.18 + 0.05 * (insurance == "Self-pay") + 0.03 * (num_meds > 12) + 0.03 * (insurance == "Medicaid")
adherence = np.where(u < adh_low, "Low", np.where(u < adh_low + 0.42, "Medium", "High"))

# dates
start = np.datetime64("2022-01-01")
adm_date = start + rng.integers(0, 1095, N).astype("timedelta64[D]")
dis_date = adm_date + los.astype("timedelta64[D]")

# target (30-day readmission)
dx_eff = pd.Series(primary_dx).map({"Heart Failure": 0.50, "COPD": 0.45, "Sepsis": 0.30, "Pneumonia": 0.20,
        "Diabetes Complications": 0.25, "Chronic Kidney Disease": 0.30, "Stroke": 0.10, "Hypertension": 0.0,
        "Fracture": -0.1, "Other": -0.1}).values
disp_eff = pd.Series(disp).map({"Left Against Medical Advice": 0.9, "Skilled Nursing Facility": 0.30, "Home Health": 0.10,
        "Rehab Facility": 0.05, "Home": 0.0}).values
adh_eff = pd.Series(adherence).map({"Low": 0.5, "Medium": 0.0, "High": -0.3}).values
ins_eff = pd.Series(insurance).map({"Medicaid": 0.2, "Self-pay": 0.15, "Medicare": 0.05, "Private": 0.0}).values
adm_eff = pd.Series(admission_type).map({"Emergency": 0.25, "Urgent": 0.10, "Elective": -0.3}).values

z = (0.012 * (age - 63) + 0.30 * charlson + 0.28 * prior_adm + 0.10 * prior_er + 0.035 * los
     + dx_eff + disp_eff + adh_eff + ins_eff + adm_eff
     - 0.45 * followup + 0.25 * (hba1c > 8) * has_diabetes + 0.25 * (creat > 1.5) + 0.30 * (hemo < 10)
     + 0.15 * (num_meds > 15) + 0.2 * (smoking == "Current") + 0.1 * (bmi > 35)
     + rng.normal(0, 0.6, N))

# calibrate the intercept so about 15.5% of patients are readmitted
lo, hi = -10, 5
for _ in range(60):
    mid = (lo + hi) / 2
    rate = (1 / (1 + np.exp(-(z + mid)))).mean()
    if rate > 0.155:
        hi = mid
    else:
        lo = mid
prob = 1 / (1 + np.exp(-(z + (lo + hi) / 2)))
readmit = (rng.random(N) < prob).astype(int)

df = pd.DataFrame({
    "patient_id": [f"P{i:07d}" for i in range(1, N + 1)],
    "admission_date": pd.to_datetime(adm_date),
    "discharge_date": pd.to_datetime(dis_date),
    "age": age, "gender": gender, "bmi": bmi, "smoking_status": smoking, "insurance_type": insurance,
    "admission_type": admission_type, "admission_source": admission_source, "primary_diagnosis": primary_dx,
    "has_diabetes": has_diabetes, "has_hypertension": has_htn, "has_heart_failure": has_hf,
    "has_ckd": has_ckd, "has_copd": has_copd, "charlson_index": charlson,
    "prior_admissions_12m": prior_adm, "prior_er_visits_6m": prior_er,
    "length_of_stay_days": los, "num_procedures": num_proc, "num_lab_tests": num_labs, "num_medications": num_meds,
    "systolic_bp": sbp, "diastolic_bp": dbp, "glucose_mg_dl": glucose, "hba1c_percent": hba1c,
    "creatinine_mg_dl": creat, "hemoglobin_g_dl": hemo, "sodium_meq_l": sodium,
    "discharge_disposition": disp, "followup_scheduled": followup, "medication_adherence": adherence,
    "readmitted_30d": readmit,
})


# realistic missing values
def mask(col, frac):
    df.loc[rng.random(N) < frac, col] = np.nan


# HbA1c is usually only tested for suspected / known diabetics
df.loc[(df.has_diabetes == 0) & (rng.random(N) < 0.65), "hba1c_percent"] = np.nan
mask("bmi", 0.03)
mask("hemoglobin_g_dl", 0.02)
mask("creatinine_mg_dl", 0.015)
mask("sodium_meq_l", 0.015)
mask("smoking_status", 0.04)

os.makedirs("data", exist_ok=True)
df["admission_date"] = df["admission_date"].dt.date
df["discharge_date"] = df["discharge_date"].dt.date
df.to_csv("data/hospital_readmission_synthetic_200k.csv.gz", index=False, compression="gzip")
print("Saved", df.shape, "| readmission rate:", round(df.readmitted_30d.mean(), 4))
