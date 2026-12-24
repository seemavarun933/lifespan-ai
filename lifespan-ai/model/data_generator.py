"""Synthetic health data generator for lifespan prediction model training.

Generates 10,000 samples with realistic epidemiological relationships
between health parameters and lifespan.
"""

import numpy as np
import pandas as pd
import os


FEATURE_NAMES = [
    'age', 'gender', 'bmi', 'systolic_bp', 'diastolic_bp',
    'cholesterol', 'blood_sugar', 'heart_rate', 'smoking_status',
    'alcohol_consumption', 'exercise_hours', 'diet_quality',
    'sleep_hours', 'stress_level', 'family_heart_disease',
    'family_cancer', 'family_diabetes'
]


def generate_health_data(n_samples=10000, random_seed=42):
    """Generate synthetic health data with realistic correlations.

    Args:
        n_samples: Number of samples to generate.
        random_seed: Random seed for reproducibility.

    Returns:
        pd.DataFrame with all 17 features plus 'lifespan' column.
    """
    np.random.seed(random_seed)

    # --- Generate features ---
    age = np.random.randint(20, 91, size=n_samples)
    gender = np.random.choice([0, 1], size=n_samples)  # 0=Male, 1=Female
    bmi = np.clip(np.random.normal(26, 6, size=n_samples), 15, 50)
    systolic_bp = np.random.randint(90, 201, size=n_samples)
    diastolic_bp = np.random.randint(60, 131, size=n_samples)
    cholesterol = np.clip(np.random.normal(210, 45, size=n_samples), 100, 400)
    blood_sugar = np.clip(np.random.normal(110, 40, size=n_samples), 70, 300)
    heart_rate = np.random.randint(50, 121, size=n_samples)
    smoking_status = np.random.choice([0, 1, 2], size=n_samples, p=[0.5, 0.25, 0.25])
    alcohol_consumption = np.random.choice([0, 1, 2], size=n_samples, p=[0.4, 0.4, 0.2])
    exercise_hours = np.clip(np.random.exponential(4, size=n_samples), 0, 20)
    diet_quality = np.random.randint(1, 11, size=n_samples)
    sleep_hours = np.clip(np.random.normal(7, 1.5, size=n_samples), 3, 12)
    stress_level = np.random.randint(1, 11, size=n_samples)
    family_heart_disease = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])
    family_cancer = np.random.choice([0, 1], size=n_samples, p=[0.75, 0.25])
    family_diabetes = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])

    # --- Calculate lifespan ---
    base_lifespan = 78.0

    lifespan = np.full(n_samples, base_lifespan, dtype=float)

    # Gender: Female (+3.5 years)
    lifespan += gender * 3.5

    # Age factor: slight reduction as age increases
    lifespan += age / 100.0 * -2

    # BMI adjustments
    bmi_adj = np.zeros(n_samples)
    bmi_adj[bmi < 18.5] = -3.0
    bmi_adj[(bmi >= 18.5) & (bmi <= 24.9)] = 0.0
    bmi_adj[(bmi > 24.9) & (bmi <= 29.9)] = -2.0
    bmi_adj[(bmi > 29.9) & (bmi <= 34.9)] = -4.0
    bmi_adj[bmi > 34.9] = -7.0
    lifespan += bmi_adj

    # Blood pressure adjustments (more severe check first)
    bp_adj = np.zeros(n_samples)
    bp_adj[(systolic_bp > 140) | (diastolic_bp > 90)] = -3.0
    bp_adj[(systolic_bp > 160) | (diastolic_bp > 100)] = -6.0
    lifespan += bp_adj

    # Cholesterol adjustments (more severe check first)
    chol_adj = np.zeros(n_samples)
    chol_adj[cholesterol > 200] = -1.5
    chol_adj[cholesterol > 240] = -3.0
    lifespan += chol_adj

    # Blood sugar adjustments (more severe check first)
    bs_adj = np.zeros(n_samples)
    bs_adj[blood_sugar > 126] = -3.0
    bs_adj[blood_sugar > 200] = -5.0
    lifespan += bs_adj

    # Heart rate adjustments
    hr_adj = np.zeros(n_samples)
    hr_adj[heart_rate > 100] = -2.0
    hr_adj[heart_rate < 60] = -1.0  # bradycardia (unless athletic, simplified)
    lifespan += hr_adj

    # Smoking adjustments
    smoking_adj = np.zeros(n_samples)
    smoking_adj[smoking_status == 1] = -3.0   # Former
    smoking_adj[smoking_status == 2] = -10.0  # Current
    lifespan += smoking_adj

    # Alcohol adjustments
    alcohol_adj = np.zeros(n_samples)
    alcohol_adj[alcohol_consumption == 1] = 1.0   # Moderate: slight benefit
    alcohol_adj[alcohol_consumption == 2] = -5.0  # Heavy
    lifespan += alcohol_adj

    # Exercise: min(exercise_hours * 0.4, 4) years added
    lifespan += np.minimum(exercise_hours * 0.4, 4.0)

    # Diet: (diet_quality - 5) * 0.6
    lifespan += (diet_quality - 5) * 0.6

    # Sleep adjustments
    sleep_adj = np.zeros(n_samples)
    sleep_adj[(sleep_hours >= 7) & (sleep_hours <= 8)] = 0.0
    sleep_adj[(sleep_hours >= 6) & (sleep_hours < 7)] = -0.5
    sleep_adj[(sleep_hours > 8) & (sleep_hours <= 9)] = -0.5
    sleep_adj[sleep_hours < 6] = -2.0
    sleep_adj[sleep_hours > 9] = -1.5
    lifespan += sleep_adj

    # Stress: max(0, (stress_level - 5)) * -0.5
    lifespan += np.maximum(0, (stress_level - 5)) * -0.5

    # Family history adjustments
    lifespan += family_heart_disease * -2.0
    lifespan += family_cancer * -1.5
    lifespan += family_diabetes * -1.0

    # Add Gaussian noise
    lifespan += np.random.normal(0, 2.0, size=n_samples)

    # Clip to valid range
    lifespan = np.clip(lifespan, 40, 110)

    # --- Build DataFrame ---
    df = pd.DataFrame({
        'age': age,
        'gender': gender,
        'bmi': np.round(bmi, 2),
        'systolic_bp': systolic_bp,
        'diastolic_bp': diastolic_bp,
        'cholesterol': np.round(cholesterol, 2),
        'blood_sugar': np.round(blood_sugar, 2),
        'heart_rate': heart_rate,
        'smoking_status': smoking_status,
        'alcohol_consumption': alcohol_consumption,
        'exercise_hours': np.round(exercise_hours, 2),
        'diet_quality': diet_quality,
        'sleep_hours': np.round(sleep_hours, 2),
        'stress_level': stress_level,
        'family_heart_disease': family_heart_disease,
        'family_cancer': family_cancer,
        'family_diabetes': family_diabetes,
        'lifespan': np.round(lifespan, 2)
    })

    return df


def save_dataset(df, filepath):
    """Save dataset to CSV.

    Args:
        df: pandas DataFrame to save.
        filepath: Output CSV file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    print(f"Dataset saved to {filepath}")


def load_dataset(filepath):
    """Load dataset from CSV.

    Args:
        filepath: Path to CSV file.

    Returns:
        pd.DataFrame loaded from the CSV.
    """
    return pd.read_csv(filepath)


if __name__ == '__main__':
    # Generate and save dataset
    df = generate_health_data()
    save_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(save_dir, exist_ok=True)
    save_dataset(df, os.path.join(save_dir, 'health_data.csv'))
    print(f"Generated {len(df)} samples")
    print(f"Lifespan stats: mean={df['lifespan'].mean():.1f}, std={df['lifespan'].std():.1f}")
    print(f"Lifespan range: [{df['lifespan'].min():.1f}, {df['lifespan'].max():.1f}]")
