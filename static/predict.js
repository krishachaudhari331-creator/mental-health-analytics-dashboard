/* ==========================================================================
   Predict tab — calls /api/models and /api/predict on the Flask backend
   ========================================================================== */

const RISK_COLORS = { Low: '#7C9885', Medium: '#D08A3E', High: '#B85C4E' };

const RISK_ICONS = {
  Low: `<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>`,
  Medium: `<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 9v4"/><path d="M12 17h.01"/><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/></svg>`,
  High: `<svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`
};

const RISK_BLURBS = {
  Low: 'Indicators are in a healthy range. Standard check-ins are enough.',
  Medium: 'Some elevated stress signals. Worth monitoring and light intervention.',
  High: 'Multiple risk factors elevated. Recommend closer follow-up / support.'
};

const CHECK_ICON = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>`;
const ALERT_ICON = `<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>`;

const RISK_PRECAUTIONS = {
  Low: {
    heading: 'Ways to stay on track',
    icon: CHECK_ICON,
    items: [
      'Keep up the current sleep, exercise and work-hour balance — it\u2019s working.',
      'Stay socially connected; regular light check-ins help catch changes early.',
      'Notice sudden shifts in mood, sleep or appetite and act on them early.',
      'Revisit this check-in periodically rather than only when stressed.'
    ]
  },
  Medium: {
    heading: 'Recommended precautions',
    icon: ALERT_ICON,
    items: [
      'Build short daily breaks into the schedule to stop stress from stacking up.',
      'Aim for 7+ hours of consistent, regular sleep.',
      'Talk to a trusted friend, mentor or counselor about current pressures.',
      'Cut evening screen time and add regular light physical activity.',
      'Re-check stress, anxiety and depression scores again in a few weeks.'
    ]
  },
  High: {
    heading: 'Precautions — please take these seriously',
    icon: ALERT_ICON,
    items: [
      'Reach out to a mental health professional or counselor as soon as possible.',
      'Avoid isolating — stay in daily contact with your support network.',
      'Where possible, reduce immediate work, academic or financial pressure.',
      'Prioritize basic needs first: sleep, nutrition and rest.',
      'If you or someone you know is in crisis or having thoughts of self-harm, contact a local crisis line or emergency services right away.'
    ]
  }
};

const DEFAULT_RISK_GUIDE = `
  <div class="risk-legend-title">Risk category guide</div>
  <div class="risk-legend-row"><span class="risk-dot" style="background:#7C9885"></span><span><strong>Low</strong> — indicators sit in a healthy range; standard check-ins are enough.</span></div>
  <div class="risk-legend-row"><span class="risk-dot" style="background:#D08A3E"></span><span><strong>Medium</strong> — some elevated stress signals worth monitoring, with light intervention.</span></div>
  <div class="risk-legend-row"><span class="risk-dot" style="background:#B85C4E"></span><span><strong>High</strong> — multiple risk factors elevated; closer follow-up or support is recommended.</span></div>
  <div class="risk-legend-footnote">Predictions are generated from patterns learned across 300,000 survey respondents in 10 countries — useful for awareness and triage, not a clinical diagnosis.</div>
`;

let LAST_ACCURACIES = null;
let LAST_DEFAULT_MODEL = null;

async function loadModelOptions(){
  const select = document.getElementById('predict-model-select');
  try {
    const res = await fetch('/api/models');
    const data = await res.json();
    select.innerHTML = data.models.map(name => {
      const acc = data.accuracies[name] ? ` (${(data.accuracies[name]*100).toFixed(1)}%)` : '';
      const sel = name === data.default ? 'selected' : '';
      return `<option value="${name}" ${sel}>${name}${acc}</option>`;
    }).join('');

    LAST_ACCURACIES = data.accuracies;
    LAST_DEFAULT_MODEL = data.default;
    renderModelAccuracyBar(data.accuracies);
    renderModelLeaderboard(data.accuracies);
  } catch (err) {
    select.innerHTML = '<option value="Gradient Boosting">Gradient Boosting</option>';
  }
}

const MODEL_DONUT_COLORS = ['#1F4A46', '#7C9885', '#D08A3E', '#B85C4E', '#5B7C99', '#A9866B'];

/* ---------- Model accuracy bar chart ---------- */
function renderModelAccuracyBar(accuracies){
  if (!accuracies) return;

  const entries = Object.entries(accuracies).sort((a, b) => b[1] - a[1]);
  const names = entries.map(e => e[0]);
  const values = entries.map(e => +(e[1] * 100).toFixed(2));
  const bestIdx = 0; // already sorted, so index 0 = best

  const colors = names.map((_, i) => (i === bestIdx ? '#1F4A46' : '#B8CDC4'));

  Plotly.newPlot('chart-model-accuracy', [{
    x: names,
    y: values,
    type: 'bar',
    text: values.map((v, i) => `${v}%${i === bestIdx ? '  \u2605' : ''}`),
    textposition: 'outside',
    marker: { color: colors }
  }], {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, sans-serif', color: '#23261F', size: 12 },
    margin: { t: 20, r: 16, l: 46, b: 80 },
    xaxis: { gridcolor: '#E4DECE', zeroline: false, linecolor: '#E4DECE', tickangle: -20 },
    yaxis: { gridcolor: '#E4DECE', zeroline: false, linecolor: '#E4DECE', title: 'Accuracy (%)', range: [0, 100] },
    showlegend: false
  }, { displayModeBar: false, responsive: true });
}

/* ---------- Model leaderboard list ---------- */
function renderModelLeaderboard(accuracies){
  const el = document.getElementById('model-leaderboard');
  if (!el || !accuracies) return;

  const entries = Object.entries(accuracies).sort((a, b) => b[1] - a[1]);
  const maxVal = entries[0][1];

  el.innerHTML = entries.map(([name, acc], i) => {
    const pct = (acc * 100).toFixed(1);
    const widthPct = (acc / maxVal) * 100;
    const color = MODEL_DONUT_COLORS[i % MODEL_DONUT_COLORS.length];
    return `
      <div class="leaderboard-row">
        <span class="leaderboard-rank mono">#${i + 1}</span>
        <div class="leaderboard-main">
          <div class="leaderboard-name-row">
            <span class="leaderboard-name">${name}</span>
            <span class="leaderboard-pct mono">${pct}%</span>
          </div>
          <div class="leaderboard-bar-track">
            <div class="leaderboard-bar-fill" style="width:${widthPct}%; background:${color};"></div>
          </div>
        </div>
      </div>`;
  }).join('');
}

/* ---------- Prediction result card ---------- */
function renderResult(data){
  const tag = document.getElementById('predict-result-tag');
  const out = document.getElementById('predict-result');
  const guide = document.getElementById('risk-guide');

  if (data.error) {
    tag.textContent = 'Error';
    tag.style.borderColor = '#B85C4E';
    tag.style.color = '#B85C4E';
    out.innerHTML = `<p class="panel-note" style="color:#B85C4E;">${data.error}</p>`;
    if (guide) guide.innerHTML = DEFAULT_RISK_GUIDE;
    return;
  }

  const category = data.risk_category;
  const color = RISK_COLORS[category] || '#1F4A46';
  const icon = RISK_ICONS[category] || '';
  const blurb = RISK_BLURBS[category] || '';

  tag.textContent = category;
  tag.style.borderColor = color;
  tag.style.color = color;

  const topProb = data.probabilities ? data.probabilities[category] : null;

  let breakdownHtml = '';
  if (data.probabilities) {
    const rows = Object.entries(data.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([label, p]) => `
        <div class="breakdown-row">
          <span class="breakdown-dot" style="background:${RISK_COLORS[label] || '#1F4A46'};"></span>
          <span class="breakdown-label">${label}</span>
          <span class="breakdown-pct mono">${(p*100).toFixed(1)}%</span>
        </div>`).join('');
    breakdownHtml = `<div class="breakdown-list">${rows}</div>`;
  }

  out.innerHTML = `
    <div class="result-card" style="--risk-color:${color};">
      <div class="result-card-badge">${icon}</div>
      <div class="result-card-body">
        <span class="result-card-eyebrow">Predicted risk category</span>
        <span class="result-card-value">${category}</span>
        <p class="result-card-blurb">${blurb}</p>
        <span class="result-card-model">Model used: <strong>${data.model}</strong></span>
      </div>
    </div>
    <div class="gauge-row">
      <div id="predict-gauge" class="gauge-chart"></div>
      ${breakdownHtml}
    </div>
  `;

  if (topProb !== null && topProb !== undefined) {
    renderResultGauge(topProb, color, category);
  }

  if (guide) {
    const p = RISK_PRECAUTIONS[category];
    if (p) {
      guide.style.setProperty('--risk-color', color);
      guide.innerHTML = `
        <div class="precaution-header">
          <span class="precaution-header-icon" style="color:${color};">${p.icon}</span>
          <span class="precaution-header-title">${p.heading}</span>
          <span class="precaution-header-tag" style="border-color:${color}; color:${color};">${category} risk</span>
        </div>
        <ul class="precaution-list">
          ${p.items.map(item => `
            <li class="precaution-item">
              <span class="precaution-item-icon" style="color:${color};">${CHECK_ICON}</span>
              <span>${item}</span>
            </li>`).join('')}
        </ul>
        <div class="risk-legend-footnote">This guidance is general and informational — not a substitute for advice from a qualified mental health professional.</div>
      `;
    } else {
      guide.innerHTML = DEFAULT_RISK_GUIDE;
    }
  }
}

/* ---------- Ring gauge for prediction confidence ---------- */
function renderResultGauge(prob, color, category){
  const pct = prob * 100;

  Plotly.newPlot('predict-gauge', [{
    values: [pct, 100 - pct],
    labels: [category, ''],
    type: 'pie',
    hole: 0.72,
    rotation: 0,
    direction: 'clockwise',
    sort: false,
    textinfo: 'none',
    hoverinfo: 'skip',
    marker: { colors: [color, '#E4DECE'] }
  }], {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    margin: { t: 10, r: 10, l: 10, b: 10 },
    showlegend: false,
    annotations: [{
      text: `<b style="font-size:30px;">${pct.toFixed(0)}%</b><br><span style="font-size:10.5px;">confidence</span>`,
      showarrow: false,
      font: { family: 'Fraunces, serif', color: color },
      x: 0.5, y: 0.5
    }]
  }, { displayModeBar: false, responsive: true });
}

function setupPredictForm(){
  const form = document.getElementById('predict-form');
  const modelSelect = document.getElementById('predict-model-select');
  if (!form) return;

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const fd = new FormData(form);
    const payload = Object.fromEntries(fd.entries());
    payload.model = modelSelect.value;

    document.getElementById('predict-result-tag').textContent = '…';
    document.getElementById('predict-result').innerHTML = '<p class="panel-note">Scoring…</p>';

    try {
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      const data = await res.json();
      renderResult(data);
    } catch (err) {
      renderResult({ error: 'Could not reach the prediction endpoint.' });
    }
  });
}

document.addEventListener('DOMContentLoaded', () => {
  loadModelOptions();
  setupPredictForm();
});
