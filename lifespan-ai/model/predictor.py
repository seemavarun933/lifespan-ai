"""Health prediction engine with risk assessment and recommendations.

Provides lifespan prediction, health scoring, risk factor identification,
and personalized health recommendations.
"""

import os
import numpy as np
import joblib


FEATURE_NAMES = [
    'age', 'gender', 'bmi', 'systolic_bp', 'diastolic_bp',
    'cholesterol', 'blood_sugar', 'heart_rate', 'smoking_status',
    'alcohol_consumption', 'exercise_hours', 'diet_quality',
    'sleep_hours', 'stress_level', 'family_heart_disease',
    'family_cancer', 'family_diabetes'
]


class HealthPredictor:
    """AI-powered health predictor for lifespan estimation and risk assessment."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_dir = os.path.join(os.path.dirname(__file__), 'saved')
        self._load_model()

    def _load_model(self):
        """Load trained model and scaler. If not found, trigger training."""
        model_path = os.path.join(self.model_dir, 'lifespan_model.keras')
        scaler_path = os.path.join(self.model_dir, 'scaler.pkl')

        if not os.path.exists(model_path) or not os.path.exists(scaler_path):
            print("Model not found. Training new model...")
            from model.trainer import train_model
            train_model()

        import tensorflow as tf
        self.model = tf.keras.models.load_model(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, health_data: dict) -> dict:
        """Make a prediction from health data dict.

        Args:
            health_data: dict with keys matching FEATURE_NAMES.

        Returns:
            dict with: predicted_lifespan, health_score, risk_level,
                       risk_factors, recommendations.
        """
        features = self._prepare_features(health_data)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        predicted_lifespan = float(self.model.predict(features_scaled, verbose=0)[0][0])
        predicted_lifespan = np.clip(predicted_lifespan, 40, 110)

        health_score = self._calculate_health_score(health_data)
        risk_level = self._assess_risk_level(health_score)
        risk_factors = self._identify_risk_factors(health_data)
        recommendations = self._generate_recommendations(health_data, risk_factors)
        precautions = self._generate_precautions(health_data, risk_factors)

        return {
            'predicted_lifespan': round(predicted_lifespan, 1),
            'health_score': round(health_score, 1),
            'risk_level': risk_level,
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'precautions': precautions
        }

    def _prepare_features(self, data: dict) -> np.ndarray:
        """Convert health data dict to feature array.

        Handles both string and numeric categorical values.

        Args:
            data: Health data dictionary.

        Returns:
            np.ndarray of shape (17,).
        """
        gender_map = {'Male': 0, 'Female': 1, 0: 0, 1: 1}
        smoking_map = {'Never': 0, 'Former': 1, 'Current': 2, 0: 0, 1: 1, 2: 2}
        alcohol_map = {'None': 0, 'Moderate': 1, 'Heavy': 2, 0: 0, 1: 1, 2: 2}

        features = np.array([
            float(data.get('age', 30)),
            float(gender_map.get(data.get('gender', 0), 0)),
            float(data.get('bmi', 25)),
            float(data.get('systolic_bp', 120)),
            float(data.get('diastolic_bp', 80)),
            float(data.get('cholesterol', 200)),
            float(data.get('blood_sugar', 100)),
            float(data.get('heart_rate', 72)),
            float(smoking_map.get(data.get('smoking_status', 0), 0)),
            float(alcohol_map.get(data.get('alcohol_consumption', 0), 0)),
            float(data.get('exercise_hours', 3)),
            float(data.get('diet_quality', 5)),
            float(data.get('sleep_hours', 7)),
            float(data.get('stress_level', 5)),
            float(1 if data.get('family_heart_disease') else 0),
            float(1 if data.get('family_cancer') else 0),
            float(1 if data.get('family_diabetes') else 0)
        ])
        return features

    # ------------------------------------------------------------------ #
    #  Health Score Calculation (0–100)
    # ------------------------------------------------------------------ #

    def _calculate_health_score(self, data: dict) -> float:
        """Calculate a composite health score from 0 to 100.

        Weighted dimensions:
            BMI (15%), Blood Pressure (15%), Cholesterol (10%),
            Blood Sugar (10%), Heart Rate (5%), Smoking (15%),
            Exercise (10%), Diet (10%), Sleep (5%), Stress (5%).

        Args:
            data: Health data dictionary.

        Returns:
            Float health score between 0 and 100.
        """
        bmi = float(data.get('bmi', 25))
        systolic = float(data.get('systolic_bp', 120))
        diastolic = float(data.get('diastolic_bp', 80))
        cholesterol = float(data.get('cholesterol', 200))
        blood_sugar = float(data.get('blood_sugar', 100))
        heart_rate = float(data.get('heart_rate', 72))
        exercise_hours = float(data.get('exercise_hours', 3))
        diet_quality = float(data.get('diet_quality', 5))
        sleep_hours = float(data.get('sleep_hours', 7))
        stress_level = float(data.get('stress_level', 5))

        # Resolve smoking status
        smoking_map = {'Never': 0, 'Former': 1, 'Current': 2, 0: 0, 1: 1, 2: 2}
        smoking = smoking_map.get(data.get('smoking_status', 0), 0)

        # --- BMI score (15%) ---
        if 18.5 <= bmi <= 24.9:
            bmi_score = 100
        elif bmi < 18.5:
            bmi_score = max(0, 100 - (18.5 - bmi) * 15)
        elif bmi <= 29.9:
            bmi_score = max(0, 100 - (bmi - 24.9) * 12)
        else:
            bmi_score = max(0, 100 - (bmi - 24.9) * 8)

        # --- Blood pressure score (15%) ---
        if systolic < 120 and diastolic < 80:
            bp_score = 100
        elif systolic < 140 and diastolic < 90:
            bp_score = 75
        elif systolic < 160 and diastolic < 100:
            bp_score = 45
        else:
            bp_score = max(0, 20 - (systolic - 160) * 0.5)

        # --- Cholesterol score (10%) ---
        if cholesterol < 200:
            chol_score = 100
        elif cholesterol < 240:
            chol_score = max(0, 100 - (cholesterol - 200) * 1.5)
        else:
            chol_score = max(0, 100 - (cholesterol - 200) * 2)

        # --- Blood sugar score (10%) ---
        if blood_sugar < 100:
            bs_score = 100
        elif blood_sugar < 126:
            bs_score = max(0, 100 - (blood_sugar - 100) * 2)
        else:
            bs_score = max(0, 100 - (blood_sugar - 100) * 3)

        # --- Heart rate score (5%) ---
        if 60 <= heart_rate <= 100:
            hr_score = 100
        elif heart_rate < 60:
            hr_score = max(0, 100 - (60 - heart_rate) * 5)
        else:
            hr_score = max(0, 100 - (heart_rate - 100) * 5)

        # --- Smoking score (15%) ---
        smoking_scores = {0: 100, 1: 50, 2: 0}
        smoke_score = smoking_scores.get(smoking, 0)

        # --- Exercise score (10%) ---
        exercise_score = min(exercise_hours / 7.0 * 100, 100)

        # --- Diet score (10%) ---
        diet_score = diet_quality * 10

        # --- Sleep score (5%) ---
        if 7 <= sleep_hours <= 8:
            sleep_score = 100
        elif 6 <= sleep_hours < 7 or 8 < sleep_hours <= 9:
            sleep_score = 75
        elif sleep_hours < 6:
            sleep_score = max(0, 50 - (6 - sleep_hours) * 20)
        else:
            sleep_score = max(0, 60 - (sleep_hours - 9) * 15)

        # --- Stress score (5%) ---
        stress_score = max(0, (10 - stress_level) * 10)

        # --- Weighted composite ---
        total_score = (
            bmi_score * 0.15
            + bp_score * 0.15
            + chol_score * 0.10
            + bs_score * 0.10
            + hr_score * 0.05
            + smoke_score * 0.15
            + exercise_score * 0.10
            + diet_score * 0.10
            + sleep_score * 0.05
            + stress_score * 0.05
        )

        return float(np.clip(total_score, 0, 100))

    # ------------------------------------------------------------------ #
    #  Risk Level Assessment
    # ------------------------------------------------------------------ #

    def _assess_risk_level(self, health_score: float) -> str:
        """Determine risk level from health score.

        Args:
            health_score: Composite score 0-100.

        Returns:
            One of 'Low', 'Moderate', 'High', 'Critical'.
        """
        if health_score >= 80:
            return 'Low'
        elif health_score >= 60:
            return 'Moderate'
        elif health_score >= 40:
            return 'High'
        else:
            return 'Critical'

    # ------------------------------------------------------------------ #
    #  Risk Factor Identification
    # ------------------------------------------------------------------ #

    def _identify_risk_factors(self, data: dict) -> list:
        """Identify individual risk factors from health parameters.

        Args:
            data: Health data dictionary.

        Returns:
            List of dicts with 'factor', 'severity', and 'detail' keys.
        """
        risks = []

        bmi = float(data.get('bmi', 25))
        systolic = float(data.get('systolic_bp', 120))
        diastolic = float(data.get('diastolic_bp', 80))
        cholesterol = float(data.get('cholesterol', 200))
        blood_sugar = float(data.get('blood_sugar', 100))
        heart_rate = float(data.get('heart_rate', 72))
        exercise_hours = float(data.get('exercise_hours', 3))
        diet_quality = float(data.get('diet_quality', 5))
        sleep_hours = float(data.get('sleep_hours', 7))
        stress_level = float(data.get('stress_level', 5))

        smoking_map = {'Never': 0, 'Former': 1, 'Current': 2, 0: 0, 1: 1, 2: 2}
        alcohol_map = {'None': 0, 'Moderate': 1, 'Heavy': 2, 0: 0, 1: 1, 2: 2}
        smoking = smoking_map.get(data.get('smoking_status', 0), 0)
        alcohol = alcohol_map.get(data.get('alcohol_consumption', 0), 0)

        # --- BMI ---
        if bmi < 18.5:
            risks.append({
                'factor': 'Underweight',
                'severity': 'moderate',
                'detail': f'BMI of {bmi:.1f} is below the healthy range (18.5–24.9).'
            })
        elif 25 <= bmi < 30:
            risks.append({
                'factor': 'Overweight',
                'severity': 'low',
                'detail': f'BMI of {bmi:.1f} indicates overweight (25–29.9).'
            })
        elif 30 <= bmi < 35:
            risks.append({
                'factor': 'Obesity Class I',
                'severity': 'moderate',
                'detail': f'BMI of {bmi:.1f} indicates Class I obesity (30–34.9).'
            })
        elif bmi >= 35:
            risks.append({
                'factor': 'Obesity Class II+',
                'severity': 'high',
                'detail': f'BMI of {bmi:.1f} indicates Class II+ obesity (≥35).'
            })

        # --- Blood Pressure ---
        if systolic > 160 or diastolic > 100:
            risks.append({
                'factor': 'Severe Hypertension',
                'severity': 'high',
                'detail': f'Blood pressure {systolic:.0f}/{diastolic:.0f} mmHg is dangerously elevated.'
            })
        elif systolic > 140 or diastolic > 90:
            risks.append({
                'factor': 'Hypertension',
                'severity': 'moderate',
                'detail': f'Blood pressure {systolic:.0f}/{diastolic:.0f} mmHg exceeds normal range.'
            })
        elif systolic > 120 or diastolic > 80:
            risks.append({
                'factor': 'Elevated Blood Pressure',
                'severity': 'low',
                'detail': f'Blood pressure {systolic:.0f}/{diastolic:.0f} mmHg is slightly elevated.'
            })

        # --- Cholesterol ---
        if cholesterol > 240:
            risks.append({
                'factor': 'High Cholesterol',
                'severity': 'high',
                'detail': f'Total cholesterol of {cholesterol:.0f} mg/dL is high (>240).'
            })
        elif cholesterol > 200:
            risks.append({
                'factor': 'Borderline High Cholesterol',
                'severity': 'moderate',
                'detail': f'Total cholesterol of {cholesterol:.0f} mg/dL is borderline high (200–240).'
            })

        # --- Blood Sugar ---
        if blood_sugar > 200:
            risks.append({
                'factor': 'Severe Hyperglycemia',
                'severity': 'high',
                'detail': f'Blood sugar of {blood_sugar:.0f} mg/dL indicates poorly controlled diabetes.'
            })
        elif blood_sugar > 126:
            risks.append({
                'factor': 'Diabetes Range Blood Sugar',
                'severity': 'moderate',
                'detail': f'Blood sugar of {blood_sugar:.0f} mg/dL is in the diabetes range (>126).'
            })
        elif blood_sugar > 100:
            risks.append({
                'factor': 'Pre-diabetes',
                'severity': 'low',
                'detail': f'Blood sugar of {blood_sugar:.0f} mg/dL is in the pre-diabetes range (100–126).'
            })

        # --- Heart Rate ---
        if heart_rate > 100:
            risks.append({
                'factor': 'Elevated Heart Rate',
                'severity': 'moderate',
                'detail': f'Resting heart rate of {heart_rate:.0f} bpm exceeds 100 (tachycardia).'
            })
        elif heart_rate < 60:
            risks.append({
                'factor': 'Low Heart Rate',
                'severity': 'low',
                'detail': f'Resting heart rate of {heart_rate:.0f} bpm is below 60 (bradycardia).'
            })

        # --- Smoking ---
        if smoking == 2:
            risks.append({
                'factor': 'Current Smoker',
                'severity': 'high',
                'detail': 'Active smoking is the leading preventable cause of death.'
            })
        elif smoking == 1:
            risks.append({
                'factor': 'Former Smoker',
                'severity': 'low',
                'detail': 'Former smoking history carries residual cardiovascular and cancer risk.'
            })

        # --- Alcohol ---
        if alcohol == 2:
            risks.append({
                'factor': 'Heavy Alcohol Consumption',
                'severity': 'high',
                'detail': 'Heavy drinking increases risk of liver disease, cancer, and heart failure.'
            })

        # --- Exercise ---
        if exercise_hours < 1:
            risks.append({
                'factor': 'Sedentary Lifestyle',
                'severity': 'high',
                'detail': f'Only {exercise_hours:.1f} hours/week of exercise is critically low.'
            })
        elif exercise_hours < 3:
            risks.append({
                'factor': 'Insufficient Exercise',
                'severity': 'moderate',
                'detail': f'{exercise_hours:.1f} hours/week is below the recommended 3–5 hours.'
            })

        # --- Diet ---
        if diet_quality <= 3:
            risks.append({
                'factor': 'Poor Diet Quality',
                'severity': 'high',
                'detail': f'Diet quality score of {diet_quality} out of 10 is very low.'
            })
        elif diet_quality <= 5:
            risks.append({
                'factor': 'Below Average Diet',
                'severity': 'moderate',
                'detail': f'Diet quality score of {diet_quality} out of 10 could be improved.'
            })

        # --- Sleep ---
        if sleep_hours < 5:
            risks.append({
                'factor': 'Severe Sleep Deprivation',
                'severity': 'high',
                'detail': f'Sleeping only {sleep_hours:.1f} hours is far below the recommended 7–8.'
            })
        elif sleep_hours < 6:
            risks.append({
                'factor': 'Sleep Deprivation',
                'severity': 'moderate',
                'detail': f'Sleeping {sleep_hours:.1f} hours is below the recommended 7–8.'
            })
        elif sleep_hours > 9:
            risks.append({
                'factor': 'Excessive Sleep',
                'severity': 'low',
                'detail': f'Sleeping {sleep_hours:.1f} hours may indicate underlying health issues.'
            })

        # --- Stress ---
        if stress_level >= 8:
            risks.append({
                'factor': 'High Stress',
                'severity': 'high',
                'detail': f'Stress level of {stress_level}/10 is critically high.'
            })
        elif stress_level >= 6:
            risks.append({
                'factor': 'Elevated Stress',
                'severity': 'moderate',
                'detail': f'Stress level of {stress_level}/10 is above average.'
            })

        # --- Family History ---
        if data.get('family_heart_disease'):
            risks.append({
                'factor': 'Family History of Heart Disease',
                'severity': 'moderate',
                'detail': 'Genetic predisposition to cardiovascular disease.'
            })
        if data.get('family_cancer'):
            risks.append({
                'factor': 'Family History of Cancer',
                'severity': 'moderate',
                'detail': 'Genetic predisposition may increase cancer risk.'
            })
        if data.get('family_diabetes'):
            risks.append({
                'factor': 'Family History of Diabetes',
                'severity': 'moderate',
                'detail': 'Genetic predisposition to diabetes.'
            })

        return risks

    # ------------------------------------------------------------------ #
    #  Recommendation Generation
    # ------------------------------------------------------------------ #

    def _generate_recommendations(self, data: dict, risk_factors: list) -> list:
        """Generate personalized health recommendations.

        Args:
            data: Health data dictionary.
            risk_factors: List of identified risk factor dicts.

        Returns:
            List of 4–8 recommendation dicts with keys:
                'category', 'title', 'description', 'priority'.
        """
        recommendations = []
        risk_names = {rf['factor'] for rf in risk_factors}
        risk_severities = {rf['factor']: rf['severity'] for rf in risk_factors}

        bmi = float(data.get('bmi', 25))
        systolic = float(data.get('systolic_bp', 120))
        cholesterol = float(data.get('cholesterol', 200))
        blood_sugar = float(data.get('blood_sugar', 100))
        exercise_hours = float(data.get('exercise_hours', 3))
        diet_quality = float(data.get('diet_quality', 5))
        sleep_hours = float(data.get('sleep_hours', 7))
        stress_level = float(data.get('stress_level', 5))

        smoking_map = {'Never': 0, 'Former': 1, 'Current': 2, 0: 0, 1: 1, 2: 2}
        alcohol_map = {'None': 0, 'Moderate': 1, 'Heavy': 2, 0: 0, 1: 1, 2: 2}
        smoking = smoking_map.get(data.get('smoking_status', 0), 0)
        alcohol = alcohol_map.get(data.get('alcohol_consumption', 0), 0)

        # --- Smoking ---
        if smoking == 2:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Quit Smoking Immediately',
                'description': (
                    'Smoking is the single most impactful risk factor. '
                    'Consider nicotine replacement therapy, counseling, or '
                    'prescription medications. Quitting can add up to 10 years '
                    'to your lifespan.'
                ),
                'priority': 'high'
            })
        elif smoking == 1:
            recommendations.append({
                'category': 'medical',
                'title': 'Monitor for Smoking-Related Conditions',
                'description': (
                    'As a former smoker, schedule regular lung screenings and '
                    'cardiovascular check-ups. Risk decreases significantly '
                    'after 5–10 years of cessation.'
                ),
                'priority': 'medium'
            })

        # --- Blood Pressure ---
        if systolic > 140:
            recommendations.append({
                'category': 'medical',
                'title': 'Manage Blood Pressure',
                'description': (
                    f'Your systolic blood pressure ({systolic:.0f} mmHg) is high. '
                    'Consult your doctor about antihypertensive medication. '
                    'Reduce sodium intake to <2,300 mg/day, practice the DASH diet, '
                    'and incorporate 30 minutes of daily aerobic activity.'
                ),
                'priority': 'high'
            })
        elif systolic > 120:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Lower Blood Pressure Naturally',
                'description': (
                    'Your blood pressure is slightly elevated. Reduce sodium intake, '
                    'increase potassium-rich foods, maintain a healthy weight, and '
                    'practice stress-reduction techniques.'
                ),
                'priority': 'medium'
            })

        # --- Exercise ---
        if exercise_hours < 1:
            recommendations.append({
                'category': 'exercise',
                'title': 'Start a Regular Exercise Routine',
                'description': (
                    'You are critically sedentary. Begin with 15-minute daily walks '
                    'and gradually build to 150 minutes of moderate aerobic activity '
                    'per week. Even small increases in activity provide significant '
                    'health benefits.'
                ),
                'priority': 'high'
            })
        elif exercise_hours < 3:
            recommendations.append({
                'category': 'exercise',
                'title': 'Increase Physical Activity',
                'description': (
                    f'At {exercise_hours:.1f} hours/week, you are below the recommended '
                    '3–5 hours. Add strength training 2 days/week and aim for '
                    '10,000 steps daily. Consider joining a fitness class for '
                    'accountability.'
                ),
                'priority': 'medium'
            })

        # --- Diet ---
        if diet_quality <= 3:
            recommendations.append({
                'category': 'diet',
                'title': 'Overhaul Your Diet',
                'description': (
                    'Your diet quality is critically low. Prioritize whole foods: '
                    'vegetables, fruits, lean proteins, whole grains, and healthy fats. '
                    'Eliminate processed foods and sugary beverages. Consider consulting '
                    'a registered dietitian.'
                ),
                'priority': 'high'
            })
        elif diet_quality <= 5:
            recommendations.append({
                'category': 'diet',
                'title': 'Improve Diet Quality',
                'description': (
                    'Aim for a Mediterranean-style diet: more fish, olive oil, nuts, '
                    'and colorful vegetables. Reduce red meat to 1–2 servings/week '
                    'and increase fiber intake to 25–30g/day.'
                ),
                'priority': 'medium'
            })

        # --- Cholesterol ---
        if cholesterol > 240:
            recommendations.append({
                'category': 'medical',
                'title': 'Address High Cholesterol',
                'description': (
                    f'Cholesterol of {cholesterol:.0f} mg/dL is high. Discuss statin '
                    'therapy with your physician. Increase soluble fiber (oats, beans), '
                    'eat fatty fish 2x/week, and limit saturated and trans fats.'
                ),
                'priority': 'high'
            })
        elif cholesterol > 200:
            recommendations.append({
                'category': 'diet',
                'title': 'Manage Cholesterol Through Diet',
                'description': (
                    'Your cholesterol is borderline high. Increase omega-3 fatty acids, '
                    'add plant sterols to your diet, and replace saturated fats with '
                    'monounsaturated fats (olive oil, avocados, nuts).'
                ),
                'priority': 'medium'
            })

        # --- Blood Sugar ---
        if blood_sugar > 200:
            recommendations.append({
                'category': 'medical',
                'title': 'Urgent Diabetes Management',
                'description': (
                    f'Blood sugar of {blood_sugar:.0f} mg/dL indicates poorly controlled '
                    'diabetes. Seek immediate medical attention. Follow prescribed '
                    'medication, monitor blood sugar daily, and adopt a low-glycemic diet.'
                ),
                'priority': 'high'
            })
        elif blood_sugar > 126:
            recommendations.append({
                'category': 'medical',
                'title': 'Diabetes Screening and Management',
                'description': (
                    'Your blood sugar is in the diabetes range. Get a comprehensive '
                    'metabolic panel and HbA1c test. Reduce refined carbohydrates, '
                    'increase fiber, and exercise regularly to improve insulin sensitivity.'
                ),
                'priority': 'high'
            })
        elif blood_sugar > 100:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Pre-diabetes Prevention',
                'description': (
                    'Your blood sugar is in the pre-diabetes range. Losing 5–7% of '
                    'body weight and exercising 150 minutes/week can reduce diabetes '
                    'risk by 58%. Limit sugary foods and refined carbohydrates.'
                ),
                'priority': 'medium'
            })

        # --- Sleep ---
        if sleep_hours < 6:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Improve Sleep Habits',
                'description': (
                    f'Sleeping only {sleep_hours:.1f} hours increases risk of obesity, '
                    'diabetes, and cardiovascular disease. Establish a consistent '
                    'sleep schedule, avoid screens 1 hour before bed, keep the room '
                    'cool and dark, and limit caffeine after 2 PM.'
                ),
                'priority': 'high'
            })
        elif sleep_hours > 9:
            recommendations.append({
                'category': 'medical',
                'title': 'Evaluate Excessive Sleep',
                'description': (
                    'Sleeping more than 9 hours regularly may indicate depression, '
                    'sleep apnea, or thyroid issues. Consult your doctor to rule out '
                    'underlying conditions.'
                ),
                'priority': 'medium'
            })

        # --- Stress ---
        if stress_level >= 8:
            recommendations.append({
                'category': 'mental_health',
                'title': 'Urgent Stress Management',
                'description': (
                    'Your stress level is critically high. Chronic stress significantly '
                    'increases risk of heart disease, depression, and immune dysfunction. '
                    'Consider cognitive behavioral therapy, daily meditation (10–20 min), '
                    'regular exercise, and setting boundaries at work.'
                ),
                'priority': 'high'
            })
        elif stress_level >= 6:
            recommendations.append({
                'category': 'mental_health',
                'title': 'Manage Stress Levels',
                'description': (
                    'Your stress is above average. Practice mindfulness meditation, '
                    'deep breathing exercises, or yoga. Ensure you take regular breaks '
                    'and maintain social connections.'
                ),
                'priority': 'medium'
            })

        # --- Alcohol ---
        if alcohol == 2:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Reduce Alcohol Consumption',
                'description': (
                    'Heavy alcohol consumption damages the liver, increases cancer risk, '
                    'and weakens the heart. Limit to ≤1 drink/day for women and '
                    '≤2 drinks/day for men. Seek support if needed.'
                ),
                'priority': 'high'
            })

        # --- BMI ---
        if bmi >= 30:
            recommendations.append({
                'category': 'exercise',
                'title': 'Weight Management Program',
                'description': (
                    f'With a BMI of {bmi:.1f}, a structured weight loss program is '
                    'recommended. Combine dietary changes with 200–300 minutes/week '
                    'of moderate exercise. A 5–10% weight reduction can significantly '
                    'improve blood pressure, cholesterol, and blood sugar.'
                ),
                'priority': 'high'
            })
        elif bmi >= 25:
            recommendations.append({
                'category': 'exercise',
                'title': 'Achieve a Healthy Weight',
                'description': (
                    f'Your BMI of {bmi:.1f} is above the healthy range. Aim for gradual '
                    'weight loss of 0.5–1 kg/week through portion control and regular '
                    'physical activity.'
                ),
                'priority': 'medium'
            })
        elif bmi < 18.5:
            recommendations.append({
                'category': 'diet',
                'title': 'Healthy Weight Gain',
                'description': (
                    f'Your BMI of {bmi:.1f} is below the healthy range. Increase '
                    'caloric intake with nutrient-dense foods: nuts, avocados, whole '
                    'grains, and lean proteins. Strength training can help build '
                    'healthy muscle mass.'
                ),
                'priority': 'medium'
            })

        # --- Family history general advice ---
        family_risks = [r for r in risk_factors if 'Family History' in r.get('factor', '')]
        if family_risks:
            conditions = [r['factor'].replace('Family History of ', '') for r in family_risks]
            recommendations.append({
                'category': 'medical',
                'title': 'Proactive Screening for Family Risks',
                'description': (
                    f'Given your family history of {", ".join(conditions)}, '
                    'schedule regular screenings and discuss preventive strategies '
                    'with your physician. Early detection is key to managing '
                    'hereditary conditions.'
                ),
                'priority': 'medium'
            })

        # --- Always include a general wellness recommendation ---
        if len(recommendations) < 4:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Maintain Regular Health Check-ups',
                'description': (
                    'Schedule annual comprehensive health screenings including blood '
                    'work, blood pressure checks, and age-appropriate cancer screenings. '
                    'Prevention and early detection are your best tools.'
                ),
                'priority': 'low'
            })

        if len(recommendations) < 4:
            recommendations.append({
                'category': 'mental_health',
                'title': 'Invest in Social Connections',
                'description': (
                    'Strong social ties are associated with a 50% increase in longevity. '
                    'Maintain close friendships, join community groups, and prioritize '
                    'quality time with loved ones.'
                ),
                'priority': 'low'
            })

        if len(recommendations) < 4:
            recommendations.append({
                'category': 'lifestyle',
                'title': 'Stay Hydrated',
                'description': (
                    'Aim for 8 glasses (2 liters) of water daily. Proper hydration '
                    'supports kidney function, cognitive performance, and cardiovascular '
                    'health.'
                ),
                'priority': 'low'
            })

        # Cap at 8 recommendations, prioritizing high-priority ones
        recommendations.sort(key=lambda r: {'high': 0, 'medium': 1, 'low': 2}[r['priority']])
        return recommendations[:8]

    def _generate_precautions(self, data: dict, risk_factors: list) -> list:
        """Generate structured AI precautions and preventive guidance.

        Args:
            data: Health data dictionary.
            risk_factors: Identified risk factors list.

        Returns:
            List of precaution items with category, title, warning, and prevention rules.
        """
        precautions = []
        systolic = float(data.get('systolic_bp', 120))
        diastolic = float(data.get('diastolic_bp', 80))
        cholesterol = float(data.get('cholesterol', 200))
        blood_sugar = float(data.get('blood_sugar', 100))
        bmi = float(data.get('bmi', 25))
        stress = float(data.get('stress_level', 5))

        smoking_map = {'Never': 0, 'Former': 1, 'Current': 2, 0: 0, 1: 1, 2: 2}
        smoking = smoking_map.get(data.get('smoking_status', 0), 0)

        # 1. Cardiovascular Precaution
        if systolic >= 140 or diastolic >= 90:
            precautions.append({
                'category': 'cardiovascular',
                'title': '🫀 High Blood Pressure Precaution',
                'warning': f'Blood pressure is severely elevated ({systolic:.0f}/{diastolic:.0f} mmHg).',
                'prevention': 'Limit sodium intake to under 2,000 mg/day, avoid acute physical overexertion, monitor daily, and seek medical evaluation.'
            })
        elif systolic >= 130 or diastolic >= 85:
            precautions.append({
                'category': 'cardiovascular',
                'title': '🫀 Elevated Blood Pressure Warning',
                'warning': f'BP is stage-1 elevated ({systolic:.0f}/{diastolic:.0f} mmHg).',
                'prevention': 'Adopt the DASH diet, practice daily stress reduction, and re-evaluate monthly.'
            })

        # 2. Metabolic Precaution
        if blood_sugar >= 126:
            precautions.append({
                'category': 'metabolic',
                'title': '🩸 High Blood Sugar Precaution',
                'warning': f'Fasting glucose of {blood_sugar:.0f} mg/dL is in diabetic range.',
                'prevention': 'Avoid refined sugars, monitor HbA1c every 3 months, and consult an endocrinologist.'
            })

        # 3. Lipid Profile Precaution
        if cholesterol >= 240:
            precautions.append({
                'category': 'cardiovascular',
                'title': '🫀 High Cholesterol Precaution',
                'warning': f'Total cholesterol of {cholesterol:.0f} mg/dL poses artery disease risks.',
                'prevention': 'Eliminate trans fats, increase soluble fiber (oats, legumes), and evaluate lipid panel with your physician.'
            })

        # 4. Smoking & Respiratory Precaution
        if smoking == 2:
            precautions.append({
                'category': 'lifestyle',
                'title': '🚬 Smoking Cessation Emergency Precaution',
                'warning': 'Current smoking exponentially increases stroke, heart failure, and lung carcinoma risks.',
                'prevention': 'Avoid secondhand smoke exposure, enroll in a cessation protocol, and perform annual spirometry screenings.'
            })

        # 5. Stress & Mental Wellness Precaution
        if stress >= 8:
            precautions.append({
                'category': 'lifestyle',
                'title': '🧠 Critical Stress Precaution',
                'warning': f'Stress level is critically high ({stress:.0f}/10), triggering chronic cortisol elevation.',
                'prevention': 'Implement mandatory 20-minute daily mindfulness breaks, limit caffeine, and establish consistent sleep rhythms.'
            })

        # Always include baseline prevention rules
        if not precautions:
            precautions.append({
                'category': 'general',
                'title': '🛡️ Preventive Wellness Guidance',
                'warning': 'Your health parameters are currently within normal baseline ranges.',
                'prevention': 'Maintain annual physician checkups, balanced nutrition, 150 mins/week physical activity, and adequate hydration.'
            })

        return precautions
