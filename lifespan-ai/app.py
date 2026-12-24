"""
LifeSpan AI - Healthcare Prediction System
Flask application with REST API endpoints & AI Agent Chatbot.
"""

import os
import json
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Lazy loading singletons
_predictor = None
_db_manager = None
_ai_agent = None


def get_predictor():
    global _predictor
    if _predictor is None:
        from model.predictor import HealthPredictor
        _predictor = HealthPredictor()
    return _predictor


def get_db():
    global _db_manager
    if _db_manager is None:
        from database.db_manager import DatabaseManager
        _db_manager = DatabaseManager()
    return _db_manager


def get_ai_agent():
    global _ai_agent
    if _ai_agent is None:
        from ai_agent.health_agent import HealthAIAgent
        _ai_agent = HealthAIAgent()
    return _ai_agent


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """Make a lifespan prediction."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400

        # Validate required fields
        required_fields = ['age', 'gender', 'bmi', 'systolic_bp', 'diastolic_bp',
                           'cholesterol', 'blood_sugar', 'heart_rate', 'smoking_status',
                           'alcohol_consumption', 'exercise_hours', 'diet_quality',
                           'sleep_hours', 'stress_level']
        for field in required_fields:
            if field not in data:
                return jsonify({'success': False, 'error': f'Missing field: {field}'}), 400

        # Make prediction
        predictor = get_predictor()
        result = predictor.predict(data)

        # Save to database
        db = get_db()
        save_data = {**data, **result}
        record_id = db.save_prediction(save_data)
        result['id'] = record_id

        return jsonify({'success': True, 'prediction': result})

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get prediction history for a session."""
    session_id = request.args.get('session_id', '')
    if not session_id:
        return jsonify({'success': False, 'error': 'session_id required'}), 400

    db = get_db()
    predictions = db.get_predictions(session_id)
    return jsonify({'success': True, 'predictions': predictions})


@app.route('/api/history/<int:prediction_id>', methods=['GET'])
def get_prediction_detail(prediction_id):
    """Get a single prediction."""
    db = get_db()
    prediction = db.get_prediction(prediction_id)
    if not prediction:
        return jsonify({'success': False, 'error': 'Not found'}), 404
    return jsonify({'success': True, 'prediction': prediction})


@app.route('/api/history/<int:prediction_id>', methods=['DELETE'])
def delete_prediction(prediction_id):
    """Delete a prediction."""
    db = get_db()
    success = db.delete_prediction(prediction_id)
    return jsonify({'success': success})


@app.route('/api/chat', methods=['POST'])
def chat_with_agent():
    """AI Health Agent Chatbot endpoint."""
    try:
        data = request.get_json() or {}
        user_message = data.get('message', '')
        context = data.get('context', {})

        agent = get_ai_agent()
        response_text = agent.chat(user_message, context)

        return jsonify({'success': True, 'response': response_text})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    print("\n[+] LifeSpan AI - Healthcare Prediction System")
    print("=" * 50)
    print("[*] Initializing components...")

    get_predictor()
    print("[OK] ML Model loaded")

    get_db()
    print("[OK] Database ready")

    get_ai_agent()
    print("[OK] AI Health Agent ready")

    print("\n[>] Starting server at http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
