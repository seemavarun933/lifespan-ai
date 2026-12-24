"""
LifeSpan AI — Clinical AI Health Agent Engine
Combines Generative LLM capabilities (Google Gemini API) with a Clinical Intelligence Engine.
"""

import os
import re

class HealthAIAgent:
    """Medical AI Agent for patient longevity consultation and health advice."""

    def __init__(self):
        self.gemini_available = False
        self._init_llm()

    def _init_llm(self):
        """Initialize Google Gemini LLM if API key is present."""
        api_key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                self.model = genai.GenerativeModel('gemini-1.5-flash')
                self.gemini_available = True
                print("[OK] Gemini AI Agent initialized with API Key")
            except Exception as e:
                print(f"[WARN] Failed to initialize Gemini API: {e}")

    def chat(self, user_message: str, context: dict = None) -> str:
        """Process user message with patient health context and return AI response.

        Args:
            user_message: User query string.
            context: Health assessment dict (vitals, score, risk factors, etc.).

        Returns:
            AI response string formatted in GitHub markdown.
        """
        if not user_message or not user_message.strip():
            return "Hello! I am your **LifeSpan AI Assistant**. How can I help you understand your health assessment, vitals, or longevity strategy today?"

        if context is None:
            context = {}

        # Attempt Gemini LLM response if configured
        if self.gemini_available:
            try:
                prompt = self._build_llm_prompt(user_message, context)
                response = self.model.generate_content(prompt)
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                print(f"[WARN] Gemini LLM generation error: {e}")

        # Fallback to Clinical Intelligence Knowledge Engine
        return self._rule_based_ai_agent(user_message.strip(), context)

    def _build_llm_prompt(self, user_message: str, context: dict) -> str:
        """Construct system prompt with context for LLM."""
        sys_prompt = (
            "You are Dr. LifeSpan AI, an expert, empathetic, board-certified longevity physician "
            "and preventive medicine AI specialist. Provide clear, supportive, evidence-based clinical "
            "guidance. Format your answer using clean markdown headers, bullet points, and bold text.\n\n"
        )
        if context:
            sys_prompt += (
                "### Patient Assessment Context:\n"
                f"- Age / Gender: {context.get('age', 'N/A')} / {context.get('gender', 'N/A')}\n"
                f"- BMI: {context.get('bmi', 'N/A')}\n"
                f"- Blood Pressure: {context.get('systolic_bp', 'N/A')}/{context.get('diastolic_bp', 'N/A')} mmHg\n"
                f"- Cholesterol: {context.get('cholesterol', 'N/A')} mg/dL\n"
                f"- Fasting Blood Sugar: {context.get('blood_sugar', 'N/A')} mg/dL\n"
                f"- Predicted Lifespan: {context.get('predicted_lifespan', 'N/A')} years\n"
                f"- Health Score: {context.get('health_score', 'N/A')} / 100\n"
                f"- Risk Level: {context.get('risk_level', 'N/A')}\n\n"
            )
        sys_prompt += f"Patient Question: {user_message}\n\nDr. LifeSpan AI Advice:"
        return sys_prompt

    def _rule_based_ai_agent(self, msg: str, ctx: dict) -> str:
        """Clinical Knowledge Engine providing structured medical responses."""
        msg_lower = msg.lower()
        
        # Extract patient context variables
        age = ctx.get('age', 35)
        bmi = ctx.get('bmi', 23.5)
        sys_bp = ctx.get('systolic_bp', 120)
        dia_bp = ctx.get('diastolic_bp', 80)
        chol = ctx.get('cholesterol', 185)
        sugar = ctx.get('blood_sugar', 95)
        score = ctx.get('health_score', 85)
        lifespan = ctx.get('predicted_lifespan', 78)
        risk = ctx.get('risk_level', 'Low')

        # Intent 1: Blood Pressure / Hypertension
        if any(w in msg_lower for w in ['bp', 'pressure', 'hypertension', 'systolic', 'diastolic']):
            if sys_bp >= 140 or dia_bp >= 90:
                return (
                    f"### 🫀 Blood Pressure Analysis ({sys_bp}/{dia_bp} mmHg)\n\n"
                    f"Your recorded blood pressure is in the **Stage 2 Hypertension** range. "
                    f"This places extra strain on your arterial walls and kidney microvasculature.\n\n"
                    f"#### 🛡️ AI Clinical Precautions:\n"
                    f"- **Sodium Restriction**: Limit daily sodium to **< 1,500 mg** per day.\n"
                    f"- **DASH Diet Protocol**: Increase potassium-rich foods (bananas, spinach, avocados) and magnesium.\n"
                    f"- **Avoid Strenuous Peak Load**: Do not perform heavy isometric lifting without medical clearance.\n\n"
                    f"#### 💡 Recommended Next Steps:\n"
                    f"1. Monitor BP twice daily (morning & evening) for 7 days.\n"
                    f"2. Consult your physician regarding antihypertensive medication options."
                )
            else:
                return (
                    f"### 🫀 Blood Pressure Overview ({sys_bp}/{dia_bp} mmHg)\n\n"
                    f"Your blood pressure is currently within optimal limits! Maintaining systolic BP below 120 mmHg "
                    f"significantly reduces your risk of vascular cognitive impairment and heart failure.\n\n"
                    f"#### 🌿 Maintenance Tips:\n"
                    f"- Engage in **150+ minutes/week** of moderate aerobic activity (brisk walking, cycling).\n"
                    f"- Practice daily deep breathing (box breathing 4-4-4-4) to lower baseline sympathetic tone."
                )

        # Intent 2: Diet, Nutrition, Meal Plan
        if any(w in msg_lower for w in ['diet', 'food', 'nutrition', 'eat', 'meal', 'plan']):
            return (
                f"### 🥗 Personalized Longevity Nutrition Plan\n\n"
                f"Based on your profile (BMI: **{bmi}**, Health Score: **{score}/100**), here is your evidence-based dietary blueprint:\n\n"
                f"#### 🥑 Recommended Core Foods:\n"
                f"- **Anti-Inflammatory Fats**: Extra virgin olive oil, wild salmon, walnuts, chia seeds.\n"
                f"- **Complex Carbohydrates**: Steel-cut oats, quinoa, lentils, berries.\n"
                f"- **Phytonutrients**: Dark leafy greens, broccoli, turmeric, green tea.\n\n"
                f"#### 🚫 Foods to Limit:\n"
                f"- Ultra-processed snacks, refined sugars, high-fructose corn syrup, and trans fats.\n\n"
                f"#### ⏱️ Intermittent Fasting Guidance:\n"
                f"Consider a **12:12 or 14:10 time-restricted feeding window** (e.g., eat between 8 AM and 6 PM) to stimulate cellular autophagy and improve insulin sensitivity."
            )

        # Intent 3: Cholesterol / Lipids
        if any(w in msg_lower for w in ['cholesterol', 'lipid', 'hdl', 'ldl', 'triglyceride']):
            return (
                f"### 🧪 Lipid Profile Guidance ({chol} mg/dL)\n\n"
                f"Your total cholesterol reading is **{chol} mg/dL**.\n\n"
                f"#### 🎯 Actionable Strategies:\n"
                f"- **Soluble Fiber**: Consume 10–25 grams daily of soluble fiber (oat bran, psyllium husk, legumes) to bind bile acids.\n"
                f"- **Plant Sterols/Stanols**: 2g/day of plant sterols can reduce LDL cholesterol by 8–10%.\n"
                f"- **Omega-3 Fatty Acids**: Supplement with high-grade EPA/DHA fish oil (1,000–2,000 mg/day).\n"
                f"- **Clinical Test**: Request a detailed ApoB and Lp(a) blood panel during your next lab visit."
            )

        # Intent 4: Diabetes / Blood Sugar / Glucose
        if any(w in msg_lower for w in ['sugar', 'glucose', 'diabetes', 'insulin', 'hba1c']):
            return (
                f"### 🩸 Glucose & Metabolic Diagnostics ({sugar} mg/dL)\n\n"
                f"Your fasting blood sugar reading is **{sugar} mg/dL**.\n\n"
                f"#### 🛡️ Metabolic Optimization Precautions:\n"
                f"- **Post-Meal Walks**: Take a 10-minute light walk immediately after meals to blunt glucose spikes.\n"
                f"- **Glycemic Load**: Pair carbohydrates with lean protein and healthy fats to slow gastric emptying.\n"
                f"- **Screening**: Schedule an HbA1c test to evaluate your 3-month average glucose baseline."
            )

        # Intent 5: Exercise, Workout, Fitness
        if any(w in msg_lower for w in ['exercise', 'workout', 'gym', 'steps', 'activity', 'fitness']):
            return (
                f"### 🏋️ Longevity Exercise Prescription\n\n"
                f"To maximize your health span and estimated lifespan (**{lifespan} years**), follow this dual-pillar routine:\n\n"
                f"#### 1. Zone 2 Endurance Training (3x per week / 45 mins)\n"
                f"- Low-intensity cardiovascular exercise (brisk incline treadmill, cycling) where you can hold a conversation.\n"
                f"- Enhances mitochondrial density and fatty acid oxidation.\n\n"
                f"#### 2. Resistance & Muscle Preserving (2-3x per week)\n"
                f"- Progressive strength training targeting major muscle groups (squats, deadlifts, push/pull exercises).\n"
                f"- Prevents age-related sarcopenia and improves insulin-dependent glucose disposal."
            )

        # Intent 6: Explain Health Score or Lifespan
        if any(w in msg_lower for w in ['score', 'lifespan', 'explain', 'risk', 'meaning', 'years']):
            return (
                f"### 📊 Health Score & Lifespan Breakdown\n\n"
                f"- **Predicted Lifespan**: **{lifespan} years**\n"
                f"- **Composite Health Score**: **{score} / 100**\n"
                f"- **Assessed Risk Level**: **{risk}**\n\n"
                f"#### How the DNN Model Calculated This:\n"
                f"Our deep neural network evaluated 17 physiological & lifestyle features. Your score reflects weighted contributions from your blood pressure ({sys_bp}/{dia_bp}), BMI ({bmi}), cholesterol ({chol} mg/dL), and fasting blood sugar ({sugar} mg/dL).\n\n"
                f"#### How to Boost Your Score:\n"
                f"Improving your exercise hours by 2 hrs/week and optimizing diet quality can increase your health score by up to **8–12 points**, directly expanding your active longevity!"
            )

        # Default General Medical Consultation Response
        return (
            f"### 🩺 LifeSpan AI Health Assistant Response\n\n"
            f"Thank you for reaching out! Based on your current clinical assessment profile:\n"
            f"- **Age**: {age} | **BMI**: {bmi} | **BP**: {sys_bp}/{dia_bp} mmHg\n"
            f"- **Health Score**: **{score}/100** ({risk})\n\n"
            f"#### 💡 Key Takeaway for Your Question (\"*{msg}*\"):\n"
            f"Optimizing cardiovascular endurance, keeping fasting glucose below 100 mg/dL, and practicing preventive screenings are the most effective ways to add quality years to your lifespan.\n\n"
            f"Feel free to ask me specific questions about **diet plans**, **exercise routines**, **lowering blood pressure**, or **understanding your lab parameters**!"
        )

