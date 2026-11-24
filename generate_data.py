import numpy as np
import pandas as pd

def generate_synthetic_icu_data(n_samples=1000, seed=42):
    np.random.seed(seed)
    
    # 1. Generate realistic baseline structured features
    data = {
        "age": np.random.randint(18, 90, n_samples),
        "heart_rate": np.random.normal(88, 18, n_samples).clip(40, 180),
        "systolic_bp": np.random.normal(115, 22, n_samples).clip(50, 220),
        "diastolic_bp": np.random.normal(72, 14, n_samples).clip(30, 130),
        "resp_rate": np.random.normal(18, 5, n_samples).clip(8, 45),
        "spo2": np.random.normal(96, 3, n_samples).clip(70, 100),
        "temp_c": np.random.normal(37.0, 0.8, n_samples).clip(34.0, 41.5),
        "lactate": np.random.exponential(1.5, n_samples).clip(0.5, 15.0),
        "creatinine": np.random.exponential(1.2, n_samples).clip(0.4, 10.0),
        "wbc": np.random.normal(10.5, 4.5, n_samples).clip(1.0, 35.0),
        "gcs": np.random.choice(range(3, 16), n_samples, p=[0.02, 0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20, 0.20])
    }
    df = pd.DataFrame(data)

    # 2. Clinical note templates
    high_risk_notes = [
        "Patient lethargic and unresponsive to verbal stimuli. Severe hypotension noted, started on norepinephrine vasopressor drip. Suspected septic shock and acute renal failure.",
        "Intubated on mechanical ventilation with high FiO2 requirements. Lab panels show worsening metabolic acidosis and elevated lactate. Guarded prognosis.",
        "Acute respiratory distress syndrome progressing rapidly. Tachycardic and hypotensive despite fluid resuscitation. Multi-organ dysfunction developing.",
        "Patient admitted post cardiac arrest. Comatose with low Glasgow Coma Scale. Requiring continuous epinephrine infusion for hemodynamic instability."
    ]
    
    moderate_risk_notes = [
        "Patient awake but tachypneic, requiring supplemental oxygen via nasal cannula. Mildly elevated white blood cell count, empiric IV antibiotics initiated for pneumonia.",
        "Hemodynamically borderline with occasional drops in blood pressure. Responding to IV fluid boluses. Monitoring urine output and renal function closely.",
        "Admitted for diabetic ketoacidosis management. Insulin drip running, electrolytes and anion gap improving gradually under ICU observation."
    ]

    low_risk_notes = [
        "Patient alert, oriented, and hemodynamically stable on room air. Vitals within normal limits. Tolerating oral diet, plan to transfer to general ward tomorrow.",
        "Post-operative ICU observation. Pain well controlled, lungs clear to auscultation, normotensive without vasopressor support. Recovery progressing well.",
        "Stable overnight with normal sinus rhythm. Lab values normalizing, afebrile, ambulating with physical therapy assistance."
    ]

    notes = []
    labels = []

    # 3. Assign notes & mortality labels based on combined physiological & clinical severity
    for idx, row in df.iterrows():
        # Compute underlying physiological risk score
        phys_risk = (
            (row["heart_rate"] > 110) * 0.8 +
            (row["systolic_bp"] < 90) * 1.2 +
            (row["spo2"] < 92) * 1.0 +
            (row["lactate"] > 3.0) * 1.5 +
            (row["creatinine"] > 2.5) * 0.8 +
            (row["gcs"] < 9) * 1.5 +
            (row["age"] > 75) * 0.5
        )
        
        # Select clinical note and add text risk component
        if phys_risk >= 2.5 or np.random.rand() < 0.12:
            note = np.random.choice(high_risk_notes)
            text_risk = 1.8
        elif phys_risk >= 1.2:
            note = np.random.choice(moderate_risk_notes)
            text_risk = 0.4
        else:
            note = np.random.choice(low_risk_notes)
            text_risk = -1.2

        # Convert combined score to probability via sigmoid
        total_logit = -2.8 + 0.65 * phys_risk + text_risk + np.random.normal(0, 0.5)
        prob = 1 / (1 + np.exp(-total_logit))
        mortality = int(np.random.rand() < prob)

        notes.append(note)
        labels.append(mortality)

    df["clinical_note"] = notes
    df["mortality"] = labels
    
    df.to_csv("icu_data.csv", index=False)
    print(f"Dataset generated: icu_data.csv ({len(df)} rows | Mortality rate: {df['mortality'].mean():.1%})")

if __name__ == "__main__":
    generate_synthetic_icu_data()