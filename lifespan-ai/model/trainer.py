"""Model trainer for the lifespan prediction deep neural network.

Trains a DNN using TensorFlow/Keras with StandardScaler preprocessing.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import tensorflow as tf


def get_model_dir():
    """Return the directory for saved model artifacts."""
    return os.path.join(os.path.dirname(__file__), 'saved')


def build_model(input_dim=17):
    """Build and compile the DNN model.

    Architecture:
        Dense(128, relu) -> BN -> Dropout(0.3)
        Dense(64, relu)  -> BN -> Dropout(0.2)
        Dense(32, relu)  -> BN -> Dropout(0.1)
        Dense(16, relu)
        Dense(1, linear)

    Args:
        input_dim: Number of input features.

    Returns:
        Compiled tf.keras Sequential model.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),

        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.1),

        tf.keras.layers.Dense(16, activation='relu'),

        tf.keras.layers.Dense(1, activation='linear'),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='mean_squared_error',
        metrics=['mae']
    )

    return model


def train_model(data_path=None):
    """Full training pipeline: load data, preprocess, train, save.

    Args:
        data_path: Path to CSV data file. If None, generates data
                   using data_generator.

    Returns:
        Tuple of (model, scaler, history).
    """
    # --- Load or generate data ---
    if data_path is not None and os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
    else:
        print("Generating synthetic training data...")
        from model.data_generator import generate_health_data
        df = generate_health_data()

    # --- Separate features and target ---
    feature_columns = [
        'age', 'gender', 'bmi', 'systolic_bp', 'diastolic_bp',
        'cholesterol', 'blood_sugar', 'heart_rate', 'smoking_status',
        'alcohol_consumption', 'exercise_hours', 'diet_quality',
        'sleep_hours', 'stress_level', 'family_heart_disease',
        'family_cancer', 'family_diabetes'
    ]
    X = df[feature_columns].values
    y = df['lifespan'].values

    # --- Train/test split ---
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Preprocessing: StandardScaler ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # --- Build model ---
    model = build_model(input_dim=X_train_scaled.shape[1])
    model.summary()

    # --- Callbacks ---
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        patience=7,
        factor=0.5,
        verbose=1
    )

    # --- Train ---
    print("\nStarting training...")
    history = model.fit(
        X_train_scaled, y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=100,
        batch_size=32,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )

    # --- Evaluate ---
    val_loss, val_mae = model.evaluate(X_val_scaled, y_val, verbose=0)
    print(f"\nValidation Loss (MSE): {val_loss:.4f}")
    print(f"Validation MAE: {val_mae:.4f}")

    # --- Save model and scaler ---
    model_dir = get_model_dir()
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, 'lifespan_model.keras')
    scaler_path = os.path.join(model_dir, 'scaler.pkl')

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    print(f"\nModel saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")

    return model, scaler, history


if __name__ == '__main__':
    model, scaler, history = train_model()
    print("Training complete!")
