-- Healthcare AI Database Schema
-- Supports MySQL

CREATE DATABASE IF NOT EXISTS healthcare_ai;
USE healthcare_ai;

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    session_id VARCHAR(36) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    
    -- Personal Information
    age INT NOT NULL,
    gender VARCHAR(10) NOT NULL,
    height FLOAT,
    weight FLOAT,
    bmi FLOAT NOT NULL,
    
    -- Vital Signs
    systolic_bp INT NOT NULL,
    diastolic_bp INT NOT NULL,
    cholesterol FLOAT NOT NULL,
    blood_sugar FLOAT NOT NULL,
    heart_rate INT NOT NULL,
    
    -- Lifestyle
    smoking_status VARCHAR(20) NOT NULL,
    alcohol_consumption VARCHAR(20) NOT NULL,
    exercise_hours FLOAT NOT NULL,
    diet_quality INT NOT NULL,
    sleep_hours FLOAT NOT NULL,
    stress_level INT NOT NULL,
    
    -- Medical History
    family_heart_disease BOOLEAN DEFAULT FALSE,
    family_cancer BOOLEAN DEFAULT FALSE,
    family_diabetes BOOLEAN DEFAULT FALSE,
    existing_conditions TEXT,
    
    -- Prediction Results
    predicted_lifespan FLOAT NOT NULL,
    health_score FLOAT NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    risk_factors JSON,
    recommendations JSON,
    
    INDEX idx_session_id (session_id),
    INDEX idx_created_at (created_at)
);
