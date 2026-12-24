/**
 * LifeSpan AI — Medical Intelligence & Longevity Application JavaScript
 */

class LifeSpanAI {
  constructor() {
    this.currentStep = 1;
    this.radarChart = null;
    this.trendChart = null;
    this.latestPrediction = null;
    this.chatOpen = false;
    
    // Persistent session ID
    this.sessionId = localStorage.getItem('lifespan_session_id');
    if (!this.sessionId) {
      this.sessionId = 'session_' + Math.random().toString(36).substring(2, 9) + '_' + Date.now();
      localStorage.setItem('lifespan_session_id', this.sessionId);
    }

    this.init();
  }

  init() {
    this.bindEvents();
    this.bindChatEvents();
    this.calculateBMI();
    this.refreshDatabaseHistory();
  }

  bindEvents() {
    // Step navigation buttons
    const btnNext1 = document.getElementById('btn-next-1');
    const btnNext2 = document.getElementById('btn-next-2');
    const btnNext3 = document.getElementById('btn-next-3');

    const btnPrev2 = document.getElementById('btn-prev-2');
    const btnPrev3 = document.getElementById('btn-prev-3');
    const btnPrev4 = document.getElementById('btn-prev-4');

    if (btnNext1) btnNext1.addEventListener('click', () => this.goToStep(2));
    if (btnNext2) btnNext2.addEventListener('click', () => this.goToStep(3));
    if (btnNext3) btnNext3.addEventListener('click', () => this.goToStep(4));

    if (btnPrev2) btnPrev2.addEventListener('click', () => this.goToStep(1));
    if (btnPrev3) btnPrev3.addEventListener('click', () => this.goToStep(2));
    if (btnPrev4) btnPrev4.addEventListener('click', () => this.goToStep(3));

    // Form submission
    const btnSubmit = document.getElementById('btn-submit');
    if (btnSubmit) {
      btnSubmit.addEventListener('click', (e) => {
        e.preventDefault();
        this.handleSubmit();
      });
    }

    // Live BMI calculations
    const heightInput = document.getElementById('height');
    const weightInput = document.getElementById('weight');
    if (heightInput) heightInput.addEventListener('input', () => this.calculateBMI());
    if (weightInput) weightInput.addEventListener('input', () => this.calculateBMI());

    // Slider badges
    const sliders = [
      { id: 'exercise_hours', badgeId: 'exercise-value', suffix: ' hrs/week' },
      { id: 'diet_quality', badgeId: 'diet-value', suffix: ' / 10' },
      { id: 'sleep_hours', badgeId: 'sleep-value', suffix: ' hrs/night' },
      { id: 'stress_level', badgeId: 'stress-value', suffix: ' / 10' }
    ];

    sliders.forEach(s => {
      const sliderEl = document.getElementById(s.id);
      const badgeEl = document.getElementById(s.badgeId);
      if (sliderEl && badgeEl) {
        sliderEl.addEventListener('input', () => {
          badgeEl.textContent = `${sliderEl.value}${s.suffix}`;
        });
      }
    });
  }

  bindChatEvents() {
    const toggleBtn = document.getElementById('ai-chat-toggle');
    const closeBtn = document.getElementById('chat-close-btn');
    const clearBtn = document.getElementById('chat-clear-btn');
    const chatForm = document.getElementById('chat-form');

    if (toggleBtn) {
      toggleBtn.addEventListener('click', () => this.toggleChatDrawer());
    }
    if (closeBtn) {
      closeBtn.addEventListener('click', () => this.toggleChatDrawer(false));
    }
    if (clearBtn) {
      clearBtn.addEventListener('click', () => this.clearChatHistory());
    }
    if (chatForm) {
      chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        const input = document.getElementById('chat-input');
        if (input && input.value.trim()) {
          const msg = input.value.trim();
          input.value = '';
          this.sendChatMessage(msg);
        }
      });
    }
  }

  toggleChatDrawer(forceState) {
    const drawer = document.getElementById('ai-chat-drawer');
    if (!drawer) return;

    if (typeof forceState === 'boolean') {
      this.chatOpen = forceState;
    } else {
      this.chatOpen = !this.chatOpen;
    }

    if (this.chatOpen) {
      drawer.classList.remove('hidden');
      document.getElementById('chat-input')?.focus();
    } else {
      drawer.classList.add('hidden');
    }
  }

  openChatWithContext() {
    this.toggleChatDrawer(true);
    if (this.latestPrediction) {
      this.sendChatMessage("Explain my latest assessment results, risk factors, and recommended precautions in detail.");
    }
  }

  sendQuickChatPrompt(promptText) {
    this.toggleChatDrawer(true);
    this.sendChatMessage(promptText);
  }

  async sendChatMessage(message) {
    // 1. Render User Message Bubble
    this.renderChatMessage(message, true);

    // 2. Render Typing Indicator
    const typingId = 'typing-' + Date.now();
    this.renderTypingIndicator(typingId);

    // 3. Prepare payload with optional health context
    const payload = {
      message: message,
      context: this.latestPrediction || {
        age: parseInt(document.getElementById('age')?.value) || 35,
        gender: document.getElementById('gender')?.value || 'Male',
        bmi: parseFloat(document.getElementById('bmi-value')?.textContent) || 23.5,
        systolic_bp: parseInt(document.getElementById('systolic_bp')?.value) || 120,
        diastolic_bp: parseInt(document.getElementById('diastolic_bp')?.value) || 80,
        cholesterol: parseInt(document.getElementById('cholesterol')?.value) || 185,
        blood_sugar: parseInt(document.getElementById('blood_sugar')?.value) || 95
      }
    };

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();

      this.removeTypingIndicator(typingId);

      if (data && data.success && data.response) {
        this.renderChatMessage(data.response, false);
      } else {
        this.renderChatMessage("I am currently processing high medical query volume. Please try again shortly!", false);
      }
    } catch (err) {
      this.removeTypingIndicator(typingId);
      this.renderChatMessage("Connecting to Dr. LifeSpan AI Agent. Please check your internet connection.", false);
    }
  }

  renderChatMessage(text, isUser = false) {
    const container = document.getElementById('chat-messages');
    if (!container) return;

    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${isUser ? 'msg-user' : 'msg-bot'}`;

    const avatar = isUser ? '👤' : '🩺';
    const formattedText = isUser ? this.escapeHtml(text) : this.formatMarkdown(text);

    msgDiv.innerHTML = `
      <div class="msg-avatar">${avatar}</div>
      <div class="msg-bubble">${formattedText}</div>
    `;

    container.appendChild(msgDiv);
    container.scrollTop = container.scrollHeight;
  }

  renderTypingIndicator(id) {
    const container = document.getElementById('chat-messages');
    if (!container) return;

    const typingDiv = document.createElement('div');
    typingDiv.className = 'message msg-bot';
    typingDiv.id = id;
    typingDiv.innerHTML = `
      <div class="msg-avatar">🩺</div>
      <div class="msg-bubble"><em>Dr. LifeSpan AI Agent is analyzing your query...</em></div>
    `;
    container.appendChild(typingDiv);
    container.scrollTop = container.scrollHeight;
  }

  removeTypingIndicator(id) {
    document.getElementById(id)?.remove();
  }

  clearChatHistory() {
    const container = document.getElementById('chat-messages');
    if (container) {
      container.innerHTML = `
        <div class="message msg-bot">
          <div class="msg-avatar">🩺</div>
          <div class="msg-bubble">
            Chat cleared! I am your <strong>LifeSpan AI Health Agent</strong>. Ask me anything about your health assessment or longevity strategies!
          </div>
        </div>
      `;
    }
  }

  formatMarkdown(text) {
    let html = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');

    // Headers
    html = html.replace(/#### (.*?)\n/g, '<h4>$1</h4>');
    html = html.replace(/### (.*?)\n/g, '<h3>$1</h3>');
    html = html.replace(/## (.*?)\n/g, '<h3>$1</h3>');

    // Bold text
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');

    // Bullet points
    html = html.replace(/- (.*?)\n/g, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');

    // Line breaks
    html = html.replace(/\n/g, '<br>');

    return html;
  }

  escapeHtml(str) {
    return str.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  calculateBMI() {
    const height = parseFloat(document.getElementById('height')?.value) || 175;
    const weight = parseFloat(document.getElementById('weight')?.value) || 72;

    const bmi = (weight / Math.pow(height / 100, 2)).toFixed(1);
    const bmiValEl = document.getElementById('bmi-value');
    const bmiClassEl = document.getElementById('bmi-class');

    if (bmiValEl) bmiValEl.textContent = bmi;

    if (bmiClassEl) {
      if (bmi < 18.5) {
        bmiClassEl.textContent = 'Underweight';
        bmiClassEl.className = 'bmi-pill pill-warning';
      } else if (bmi <= 24.9) {
        bmiClassEl.textContent = 'Normal Weight';
        bmiClassEl.className = 'bmi-pill pill-success';
      } else if (bmi <= 29.9) {
        bmiClassEl.textContent = 'Overweight';
        bmiClassEl.className = 'bmi-pill pill-warning';
      } else {
        bmiClassEl.textContent = 'Obese';
        bmiClassEl.className = 'bmi-pill pill-danger';
      }
    }
  }

  goToStep(stepNumber) {
    if (stepNumber > this.currentStep) {
      if (!this.validateCurrentStep(this.currentStep)) return;
    }

    this.currentStep = stepNumber;

    // Update Step Indicator UI
    document.querySelectorAll('.step-indicator .step').forEach(stepEl => {
      const stepIdx = parseInt(stepEl.dataset.step);
      stepEl.classList.remove('active', 'completed');
      if (stepIdx === this.currentStep) {
        stepEl.classList.add('active');
      } else if (stepIdx < this.currentStep) {
        stepEl.classList.add('completed');
      }
    });

    // Toggle Form Step Views
    document.querySelectorAll('.form-step').forEach((formStepEl, idx) => {
      if (idx + 1 === this.currentStep) {
        formStepEl.classList.add('active');
      } else {
        formStepEl.classList.remove('active');
      }
    });
  }

  validateCurrentStep(stepNumber) {
    const stepEl = document.getElementById(`step-${stepNumber}`);
    if (!stepEl) return true;

    const requiredInputs = stepEl.querySelectorAll('[required]');
    for (let input of requiredInputs) {
      if (!input.value.trim()) {
        this.showToast(`Please fill out ${input.previousElementSibling?.textContent || 'required fields'}`, 'error');
        input.focus();
        return false;
      }
    }
    return true;
  }

  async handleSubmit() {
    const loadingOverlay = document.getElementById('loading-overlay');
    if (loadingOverlay) loadingOverlay.classList.remove('hidden');

    const height = parseFloat(document.getElementById('height').value) || 175;
    const weight = parseFloat(document.getElementById('weight').value) || 72;
    const bmi = parseFloat((weight / Math.pow(height / 100, 2)).toFixed(1));

    const payload = {
      age: parseInt(document.getElementById('age').value) || 35,
      gender: document.getElementById('gender').value || 'Male',
      height: height,
      weight: weight,
      bmi: bmi,
      systolic_bp: parseInt(document.getElementById('systolic_bp').value) || 120,
      diastolic_bp: parseInt(document.getElementById('diastolic_bp').value) || 80,
      cholesterol: parseInt(document.getElementById('cholesterol').value) || 185,
      blood_sugar: parseInt(document.getElementById('blood_sugar').value) || 95,
      heart_rate: parseInt(document.getElementById('heart_rate').value) || 72,
      smoking_status: document.getElementById('smoking_status').value || 'Never',
      alcohol_consumption: document.getElementById('alcohol_consumption').value || 'None',
      exercise_hours: parseFloat(document.getElementById('exercise_hours').value) || 4.0,
      diet_quality: parseInt(document.getElementById('diet_quality').value) || 7,
      sleep_hours: parseFloat(document.getElementById('sleep_hours').value) || 7.5,
      stress_level: parseInt(document.getElementById('stress_level').value) || 4,
      family_heart_disease: document.getElementById('family_heart_disease').checked ? 1 : 0,
      family_cancer: document.getElementById('family_cancer').checked ? 1 : 0,
      family_diabetes: document.getElementById('family_diabetes').checked ? 1 : 0,
      existing_conditions: document.getElementById('existing_conditions').value || 'None',
      session_id: this.sessionId
    };

    try {
      // 4-second API timeout fallback
      const fetchPromise = fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      }).then(res => res.json());

      const timeoutPromise = new Promise((_, reject) =>
        setTimeout(() => reject(new Error('API Timeout')), 4000)
      );

      const data = await Promise.race([fetchPromise, timeoutPromise]);

      if (data && data.success && data.prediction) {
        this.latestPrediction = data.prediction;
        this.displayResults(data.prediction);
      } else {
        throw new Error(data.error || 'Prediction failed');
      }
    } catch (err) {
      console.warn('[LifeSpan AI] Falling back to client-side prediction:', err.message);
      const fallbackPrediction = this.estimateClientSide(payload);
      this.latestPrediction = fallbackPrediction;
      this.displayResults(fallbackPrediction);
      this.showToast('Assessment generated using client-side clinical model', 'info');
    } finally {
      if (loadingOverlay) loadingOverlay.classList.add('hidden');
    }
  }

  estimateClientSide(p) {
    let score = 100;
    const riskFactors = [];
    const precautions = [];
    const recommendations = [];

    // Blood Pressure
    if (p.systolic_bp >= 140 || p.diastolic_bp >= 90) {
      score -= 15;
      riskFactors.push({ factor: 'Hypertension', level: 'High', description: `BP ${p.systolic_bp}/${p.diastolic_bp} mmHg exceeds optimal range` });
      precautions.push({
        title: '🫀 High Blood Pressure Precaution',
        warning: `BP ${p.systolic_bp}/${p.diastolic_bp} mmHg exceeds optimal range`,
        prevention: 'Monitor blood pressure daily; limit dietary sodium under 2,000 mg/day.'
      });
      recommendations.push({
        title: 'Adopt DASH Diet',
        description: 'Increase potassium and magnesium intake to naturally reduce vascular resistance.',
        priority: 'high'
      });
    }

    // BMI
    if (p.bmi >= 30) {
      score -= 12;
      riskFactors.push({ factor: 'Clinical Obesity', level: 'High', description: `BMI ${p.bmi} increases metabolic strain` });
      precautions.push({
        title: '⚖️ Weight Management Precaution',
        warning: `BMI ${p.bmi} increases metabolic and cardiovascular strain`,
        prevention: 'Consult a dietitian for structured caloric deficit and body composition tracking.'
      });
    }

    // Smoking
    if (p.smoking_status === 'Current') {
      score -= 20;
      riskFactors.push({ factor: 'Active Smoking', level: 'Critical', description: 'Significantly accelerates vascular aging' });
      precautions.push({
        title: '🚬 Smoking Cessation Emergency Precaution',
        warning: 'Active smoking is the leading preventable cause of cardiovascular mortality.',
        prevention: 'Immediate smoking cessation plan; explore nicotine replacement or therapy.'
      });
    }

    score = Math.max(35, Math.min(99, score));
    const expectedRemaining = Math.max(5, Math.round((82 - p.age) * (score / 100)));
    const predictedLifespan = p.age + expectedRemaining;

    let riskLevel = 'Low Risk';
    if (score < 50) riskLevel = 'Very High Risk';
    else if (score < 65) riskLevel = 'High Risk';
    else if (score < 80) riskLevel = 'Moderate Risk';

    if (precautions.length === 0) {
      precautions.push({
        title: '🛡️ Routine Health Maintenance',
        warning: 'Vitals currently in normal baseline range.',
        prevention: 'Maintain annual checkups and routine blood panels.'
      });
    }
    if (recommendations.length === 0) {
      recommendations.push({
        title: 'Maintain Active Lifestyle',
        description: 'Continue 150 min/week physical exercise and balanced Mediterranean nutrition.',
        priority: 'medium'
      });
    }

    return {
      predicted_lifespan: predictedLifespan,
      health_score: score,
      risk_level: riskLevel,
      risk_factors: riskFactors,
      precautions: precautions,
      recommendations: recommendations,
      timestamp: new Date().toISOString()
    };
  }

  displayResults(pred) {
    const resultsSection = document.getElementById('results-section');
    if (!resultsSection) return;

    resultsSection.classList.remove('hidden');

    // Date
    const reportDate = document.getElementById('report-date');
    if (reportDate) reportDate.textContent = new Date().toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });

    // Lifespan & Score
    const lifespanVal = document.getElementById('lifespan-value');
    const scoreVal = document.getElementById('score-value');
    const scoreBar = document.getElementById('score-bar');

    if (lifespanVal) lifespanVal.textContent = pred.predicted_lifespan || '--';
    if (scoreVal) scoreVal.textContent = pred.health_score || '--';
    if (scoreBar) scoreBar.style.width = `${pred.health_score || 50}%`;

    // Risk Badge
    const riskBadge = document.getElementById('risk-badge');
    if (riskBadge) {
      riskBadge.textContent = pred.risk_level || 'Moderate Risk';
      const lvl = (pred.risk_level || '').toLowerCase();
      if (lvl.includes('low')) riskBadge.className = 'risk-badge badge-low';
      else if (lvl.includes('very high') || lvl.includes('critical')) riskBadge.className = 'risk-badge badge-critical';
      else if (lvl.includes('high')) riskBadge.className = 'risk-badge badge-high';
      else riskBadge.className = 'risk-badge badge-mod';
    }

    // Risk Factors List
    const riskListEl = document.getElementById('risk-factors-list');
    if (riskListEl) {
      riskListEl.innerHTML = '';
      const factors = pred.risk_factors || [];
      if (factors.length === 0) {
        riskListEl.innerHTML = '<div class="risk-item"><span class="risk-dot dot-success"></span> No critical risk factors identified. Excellent health status!</div>';
      } else {
        factors.forEach(f => {
          const factorText = typeof f === 'object' ? `<strong>${f.factor}</strong>: ${f.detail || f.description || ''}` : f;
          riskListEl.innerHTML += `
            <div class="risk-item">
              <span class="risk-dot dot-danger"></span>
              <span>${factorText}</span>
            </div>
          `;
        });
      }
    }

    // AI Precautions & Clinical Prevention Guidance List (ROBUST OBJECT & STRING HANDLER)
    const precListEl = document.getElementById('precautions-list');
    if (precListEl) {
      precListEl.innerHTML = '';
      const precs = pred.precautions || [];
      if (precs.length === 0) {
        precListEl.innerHTML = '<p class="precaution-prevention">No critical clinical precautions needed. Maintain routine checkups.</p>';
      } else {
        precs.forEach(p => {
          if (typeof p === 'object' && p !== null) {
            precListEl.innerHTML += `
              <div class="precaution-card">
                <div class="precaution-header">
                  <span class="precaution-title">${p.title || '🫀 Health Precaution'}</span>
                  ${p.category ? `<span class="category-pill">${p.category}</span>` : ''}
                </div>
                ${p.warning ? `<p class="precaution-warning"><strong>Warning Sign:</strong> ${p.warning}</p>` : ''}
                ${p.prevention ? `<p class="precaution-prevention"><strong>Clinical Prevention Protocol:</strong> ${p.prevention}</p>` : ''}
              </div>
            `;
          } else {
            precListEl.innerHTML += `
              <div class="precaution-card">
                <p class="precaution-prevention"><strong>Clinical Prevention Rule:</strong> ${p}</p>
              </div>
            `;
          }
        });
      }
    }

    // Recommendations List (ROBUST OBJECT & STRING HANDLER)
    const recListEl = document.getElementById('recommendations-list');
    if (recListEl) {
      recListEl.innerHTML = '';
      const recs = pred.recommendations || [];
      if (recs.length === 0) {
        recListEl.innerHTML = '<p class="rec-description">Continue overall healthy physical activity and nutrition.</p>';
      } else {
        recs.forEach(r => {
          if (typeof r === 'object' && r !== null) {
            const priorityClass = r.priority ? `priority-${r.priority}` : 'priority-medium';
            recListEl.innerHTML += `
              <div class="recommendation-card">
                <div class="rec-card-header">
                  <span class="rec-title">💡 ${r.title || 'Longevity Recommendation'}</span>
                  ${r.priority ? `<span class="priority-badge ${priorityClass}">${r.priority.toUpperCase()} PRIORITY</span>` : ''}
                </div>
                <p class="rec-description">${r.description || ''}</p>
              </div>
            `;
          } else {
            recListEl.innerHTML += `
              <div class="recommendation-card">
                <p class="rec-description">💡 ${r}</p>
              </div>
            `;
          }
        });
      }
    }

    // Render Radar Chart
    this.renderRadarChart(pred);

    // Scroll to results smoothly
    resultsSection.scrollIntoView({ behavior: 'smooth' });

    // Refresh History Table
    this.refreshDatabaseHistory();
  }

  renderRadarChart(pred) {
    const canvas = document.getElementById('radar-chart');
    if (!canvas) return;

    if (this.radarChart) {
      this.radarChart.destroy();
    }

    const ctx = canvas.getContext('2d');
    const score = pred.health_score || 75;

    this.radarChart = new Chart(ctx, {
      type: 'radar',
      data: {
        labels: ['Cardiovascular', 'Metabolic', 'Lifestyle', 'Stress Index', 'Longevity Potential'],
        datasets: [{
          label: 'Health Dimensions',
          data: [
            Math.min(100, Math.max(20, score + 5)),
            Math.min(100, Math.max(20, score - 3)),
            Math.min(100, Math.max(20, score + 2)),
            Math.min(100, Math.max(20, score - 5)),
            score
          ],
          backgroundColor: 'rgba(15, 118, 110, 0.2)',
          borderColor: '#0f766e',
          pointBackgroundColor: '#0f766e',
          pointBorderColor: '#fff',
          pointHoverBackgroundColor: '#fff',
          pointHoverBorderColor: '#0f766e'
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          r: {
            angleLines: { color: '#e2e8f0' },
            grid: { color: '#e2e8f0' },
            suggestedMin: 0,
            suggestedMax: 100
          }
        },
        plugins: {
          legend: { display: false }
        }
      }
    });
  }

  async refreshDatabaseHistory() {
    try {
      const res = await fetch(`/api/history?session_id=${this.sessionId}`);
      const data = await res.json();

      if (data && data.success) {
        this.renderHistoryUI(data.predictions || []);
      }
    } catch (err) {
      console.warn('[LifeSpan AI] Unable to fetch history:', err.message);
    }
  }

  renderHistoryUI(predictions) {
    // Stats Summary
    const totalEl = document.getElementById('db-stat-total');
    const avgEl = document.getElementById('db-stat-avg-score');
    const latestEl = document.getElementById('db-stat-latest-lifespan');

    if (totalEl) totalEl.textContent = predictions.length;

    if (predictions.length > 0) {
      const avgScore = (predictions.reduce((acc, curr) => acc + (curr.health_score || 0), 0) / predictions.length).toFixed(1);
      if (avgEl) avgEl.textContent = `${avgScore} / 100`;

      const latestLifespan = predictions[0].predicted_lifespan || '--';
      if (latestEl) latestEl.textContent = `${latestLifespan} yrs`;
    } else {
      if (avgEl) avgEl.textContent = '--';
      if (latestEl) latestEl.textContent = '--';
    }

    // Table Rows
    const tbody = document.getElementById('db-history-tbody');
    if (tbody) {
      tbody.innerHTML = '';
      if (predictions.length === 0) {
        tbody.innerHTML = '<tr><td colspan="8" style="text-align: center; color: var(--color-text-muted);">No recorded assessments found in database. Complete an assessment above to log data.</td></tr>';
      } else {
        predictions.forEach(p => {
          const ts = p.timestamp ? new Date(p.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : 'Recent';
          tbody.innerHTML += `
            <tr>
              <td><strong>#${p.id || '--'}</strong></td>
              <td>${ts}</td>
              <td>${p.age || 35} / ${p.gender || 'Male'}</td>
              <td>${p.systolic_bp || 120}/${p.diastolic_bp || 80} mmHg</td>
              <td><strong>${p.health_score || '--'}</strong></td>
              <td><span class="risk-badge ${this.getRiskBadgeClass(p.risk_level)}">${p.risk_level || 'Moderate'}</span></td>
              <td><strong>${p.predicted_lifespan || '--'} yrs</strong></td>
              <td>
                <button class="btn-delete" onclick="app.deleteRecord(${p.id})">Delete</button>
              </td>
            </tr>
          `;
        });
      }
    }

    // Render Trend Chart
    this.renderTrendChart(predictions);
  }

  getRiskBadgeClass(riskLevel) {
    const lvl = (riskLevel || '').toLowerCase();
    if (lvl.includes('low')) return 'badge-low';
    if (lvl.includes('very high') || lvl.includes('critical')) return 'badge-critical';
    if (lvl.includes('high')) return 'badge-high';
    return 'badge-mod';
  }

  renderTrendChart(predictions) {
    const canvas = document.getElementById('db-trend-chart');
    if (!canvas) return;

    if (this.trendChart) {
      this.trendChart.destroy();
    }

    const reversed = [...predictions].reverse();
    const labels = reversed.map((p, idx) => `Test #${p.id || idx + 1}`);
    const scores = reversed.map(p => p.health_score || 50);

    const ctx = canvas.getContext('2d');
    this.trendChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels: labels.length > 0 ? labels : ['No Data'],
        datasets: [{
          label: 'Health Score Trend',
          data: scores.length > 0 ? scores : [0],
          borderColor: '#0f766e',
          backgroundColor: 'rgba(15, 118, 110, 0.1)',
          fill: true,
          tension: 0.3,
          pointRadius: 5,
          pointBackgroundColor: '#0f766e'
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          y: {
            min: 0,
            max: 100,
            grid: { color: '#e2e8f0' }
          },
          x: {
            grid: { display: false }
          }
        },
        plugins: {
          legend: { display: false }
        }
      }
    });
  }

  async deleteRecord(id) {
    if (!confirm(`Are you sure you want to delete database record #${id}?`)) return;

    try {
      const res = await fetch(`/api/history/${id}`, { method: 'DELETE' });
      const data = await res.json();
      if (data && data.success) {
        this.showToast(`Record #${id} deleted from database`, 'success');
        this.refreshDatabaseHistory();
      } else {
        this.showToast('Failed to delete record', 'error');
      }
    } catch (err) {
      this.showToast('Error connecting to database', 'error');
    }
  }

  resetForm() {
    this.goToStep(1);
    const resultsSection = document.getElementById('results-section');
    if (resultsSection) resultsSection.classList.add('hidden');
    document.getElementById('assessment-section')?.scrollIntoView({ behavior: 'smooth' });
  }

  showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;

    container.appendChild(toast);

    setTimeout(() => {
      toast.remove();
    }, 3500);
  }
}
