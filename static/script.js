/* ==========================================================================
   Mental Health Dashboard — chart rendering
   Data source: DATA (aggregated from project4.csv, 300,000 respondents)
   ========================================================================== */

const COLORS = {
  teal: '#1F4A46',
  tealDeep: '#16332F',
  sage: '#7C9885',
  ochre: '#D08A3E',
  brick: '#B85C4E',
  brickSoft: '#E7C9C2',
  sky: '#5B7C99',
  ink: '#23261F',
  inkSoft: '#6B6759',
  line: '#E4DECE',
  paper: '#F5F2EA'
};

const GENDER_COLORS = {
  'Female': COLORS.brick,
  'Male': COLORS.teal,
  'Non-binary': COLORS.ochre,
  'Prefer not to say': COLORS.sky
};

const METRIC_COLORS = {
  stress: '#B85C4E',
  anxiety: '#5B7C99',
  depression: '#7C9885'
};

const baseFont = { family: 'Inter, sans-serif', color: COLORS.ink, size: 12 };
const titleFont = { family: 'Fraunces, serif', color: COLORS.tealDeep, size: 14 };

const baseLayout = () => ({
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: 'rgba(0,0,0,0)',
  font: baseFont,
  margin: { t: 10, r: 16, l: 46, b: 46 },
  legend: { orientation: 'h', y: -0.22, font: { size: 11 } },
  xaxis: { gridcolor: COLORS.line, zeroline: false, linecolor: COLORS.line },
  yaxis: { gridcolor: COLORS.line, zeroline: false, linecolor: COLORS.line }
});

const config = { displayModeBar: false, responsive: true };

/* ---------- KPI strip ---------- */
function renderKPIs(){
  // Respondents, Avg Stress, Avg Anxiety, and Avg Work Hours are now rendered
  // server-side by Flask (see the {{ }} values in dashboard.html).
  // Only "High Risk Cohort" still comes from the precomputed data.js aggregate,
  // since the Flask route doesn't calculate that one yet.
  const k = DATA.kpis;
  document.getElementById('kpi-risk').textContent = k.pct_high_risk + '%';
}

/* ---------- 1. Avg stress score by age, split by gender ---------- */
function getAgeBands(ages){
  const min = Math.min(...ages), max = Math.max(...ages);
  const bands = [];
  for (let start = Math.floor(min / 5) * 5; start <= max; start += 5) {
    const end = Math.min(start + 4, max);
    bands.push({ value: `${start}-${end}`, label: `${start}–${end} yrs`, start, end });
  }
  return bands;
}

function chartAgeStressGender(band){
  const { ages, genders, data } = DATA.age_stress_gender;
  const visibleAges = band && band !== 'all'
    ? ages.filter(a => a >= Number(band.split('-')[0]) && a <= Number(band.split('-')[1]))
    : ages;

  const traces = genders.map(gnd => ({
    x: visibleAges,
    y: visibleAges.map(a => {
      const row = data.find(d => d.age === a && d.gender === gnd);
      return row ? row.stress_score : null;
    }),
    name: gnd,
    type: 'bar',
    marker: { color: GENDER_COLORS[gnd] }
  }));
  Plotly.newPlot('chart-age-stress', traces, {
    ...baseLayout(),
    barmode: 'group',
    xaxis: { ...baseLayout().xaxis, title: 'Age', type: 'category' },
    yaxis: { ...baseLayout().yaxis, title: 'Avg stress score' }
  }, config);
}

/* ---------- 2. Age-band filter setup ---------- */
function setupAgeBandSelect(){
  const select = document.getElementById('age-band-select');
  const { ages } = DATA.age_stress_gender;
  const bands = getAgeBands(ages);
  const options = ['<option value="all">All ages</option>']
    .concat(bands.map(b => `<option value="${b.value}">${b.label}</option>`));
  select.innerHTML = options.join('');
  select.value = 'all';
  chartAgeStressGender('all');
  select.addEventListener('change', () => chartAgeStressGender(select.value));
}

/* ---------- Population by country (all countries) ---------- */
function chartCountryPopulation(){
  const { labels, values } = DATA.all_countries;
  const sorted = labels.map((l,i)=>({l, v: values[i]})).sort((a,b)=>b.v-a.v);
  Plotly.newPlot('chart-country-pop', [{
    x: sorted.map(d=>d.l),
    y: sorted.map(d=>d.v),
    type: 'bar',
    text: sorted.map(d=>d.v.toLocaleString()),
    textposition: 'outside',
    marker: { color: COLORS.teal }
  }], {
    ...baseLayout(),
    xaxis: { ...baseLayout().xaxis, title: 'Country' },
    yaxis: { ...baseLayout().yaxis, title: 'Respondents' },
    showlegend: false
  }, config);
}

/* ---------- 3. Risk vs avg work hours ---------- */
function chartRiskWorkHours(){
  const { x, y } = DATA.risk_work_hours;
  Plotly.newPlot('chart-risk-hours', [{
    x, y,
    type: 'scatter',
    mode: 'lines+markers',
    line: { color: COLORS.brick, width: 3, shape: 'spline' },
    marker: { color: COLORS.brick, size: 7 }
  }], {
    ...baseLayout(),
    xaxis: { ...baseLayout().xaxis, title: 'Mental health risk (1–10)', dtick: 1 },
    yaxis: { ...baseLayout().yaxis, title: 'Avg work hours / week' },
    showlegend: false
  }, config);
}

/* ---------- 4. Age distribution by gender (box, precomputed stats) ---------- */
function chartAgeByGender(){
  const box = DATA.age_by_gender_box;
  const genders = Object.keys(box);
  const traces = genders.map(gnd => {
    const s = box[gnd];
    return {
      type: 'box',
      name: gnd,
      lowerfence: [s.min], q1: [s.q1], median: [s.median], q3: [s.q3], upperfence: [s.max],
      x: [gnd],
      marker: { color: GENDER_COLORS[gnd] },
      fillcolor: GENDER_COLORS[gnd],
      opacity: 0.75,
      showlegend: false
    };
  });
  const layout = {
    ...baseLayout(),
    yaxis: { ...baseLayout().yaxis, title: 'Age' },
    shapes: [{
      type: 'line', x0: -0.5, x1: genders.length - 0.5,
      y0: DATA.mean_age, y1: DATA.mean_age,
      line: { color: COLORS.brick, dash: 'dash', width: 1.5 }
    }],
    annotations: [{
      x: genders.length - 1, y: DATA.mean_age, xanchor: 'right', yanchor: 'bottom',
      text: `Mean age = ${DATA.mean_age}`, showarrow: false,
      font: { color: COLORS.brick, size: 11 }
    }]
  };
  Plotly.newPlot('chart-age-gender-box', traces, layout, config);
}

/* ---------- 5. Occupation distribution (pie) ---------- */
function chartOccupationDist(){
  const { labels, values } = DATA.occupation_dist;
  Plotly.newPlot('chart-occ-pie', [{
    labels, values, type: 'pie', hole: 0.45,
    textinfo: 'label+percent',
    marker: { colors: [COLORS.teal, COLORS.sage, COLORS.ochre, COLORS.brick, COLORS.sky,
      '#3E6E68', '#A9C1AC', '#E3AE72', '#CE897C', '#89A4B8'] }
  }], { ...baseLayout(), showlegend: false }, config);
}

/* ---------- 6. Interactive: risk distribution by occupation ---------- */
function chartRiskByOccupation(occ){
  let d;
  if (occ === 'All Occupations') {
    const levels = [1,2,3,4,5,6,7,8,9,10];
    const allOccData = Object.values(DATA.risk_by_occupation);
    d = {
      x: levels,
      y: levels.map((_, i) => allOccData.reduce((sum, o) => sum + o.y[i], 0))
    };
  } else {
    d = DATA.risk_by_occupation[occ];
  }
  Plotly.newPlot('chart-risk-occ', [{
    x: d.x, y: d.y, type: 'bar',
    text: d.y, textposition: 'outside',
    marker: { color: COLORS.ochre }
  }], {
    ...baseLayout(),
    xaxis: { ...baseLayout().xaxis, title: 'Mental health risk (1–10)', dtick: 1 },
    yaxis: { ...baseLayout().yaxis, title: 'Respondents' },
    showlegend: false
  }, config);
}

/* ---------- KPI cards, filtered by occupation ---------- */
function updateKPICardsForOccupation(occ){
  const k = DATA.occupation_kpis && DATA.occupation_kpis[occ];
  if (!k) return;

  document.getElementById('kpi-total').textContent = k.total.toLocaleString();
  document.getElementById('kpi-total-meta').textContent = k.total.toLocaleString();
  document.getElementById('kpi-stress').innerHTML = `${k.avg_stress}<span class="unit">/ 10</span>`;
  document.getElementById('kpi-anxiety').innerHTML = `${k.avg_anxiety}<span class="unit">/ 10</span>`;
  document.getElementById('kpi-risk').textContent = `${k.pct_high_risk}%`;
  document.getElementById('kpi-hours').innerHTML = `${k.avg_work_hours}<span class="unit">/ wk</span>`;

  const bar = document.getElementById('kpi-filter-bar');
  const label = document.getElementById('kpi-filter-label');
  if (bar && label) {
    label.textContent = occ;
    bar.style.display = occ === 'All Occupations' ? 'none' : 'flex';
  }
}

function setupOccupationSelect(){
  const select = document.getElementById('occ-select');
  const occs = Object.keys(DATA.risk_by_occupation).sort();
  const options = ['<option value="All Occupations">All Occupations</option>']
    .concat(occs.map(o => `<option value="${o}">${o}</option>`));
  select.innerHTML = options.join('');
  select.value = 'All Occupations';
  chartRiskByOccupation(select.value);
  updateKPICardsForOccupation(select.value);

  select.addEventListener('change', () => {
    chartRiskByOccupation(select.value);
    updateKPICardsForOccupation(select.value);
  });

  const resetBtn = document.getElementById('kpi-filter-reset');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      select.value = 'All Occupations';
      chartRiskByOccupation(select.value);
      updateKPICardsForOccupation(select.value);
    });
  }
}

/* ---------- 7. Correlation heatmap ---------- */
function chartHeatmap(){
  const { z, labels } = DATA.heatmap;
  Plotly.newPlot('chart-heatmap', [{
    z, x: labels, y: labels, type: 'heatmap',
    colorscale: [[0, '#E7C9C2'], [0.5, '#F5F2EA'], [1, '#1F4A46']],
    zmid: 0,
    texttemplate: '%{z}',
    textfont: { size: 9 },
    colorbar: { thickness: 12 }
  }], {
    ...baseLayout(),
    margin: { t: 10, r: 16, l: 110, b: 100 },
    xaxis: { ...baseLayout().xaxis, tickangle: -45 }
  }, config);
}

/* ---------- 8. Gender distribution (pie) ---------- */
function chartGenderDist(){
  const { labels, values } = DATA.gender_dist;
  Plotly.newPlot('chart-gender-pie', [{
    labels, values, type: 'pie', hole: 0.45,
    textinfo: 'label+percent',
    marker: { colors: labels.map(g => GENDER_COLORS[g]) }
  }], { ...baseLayout(), showlegend: false }, config);
}

/* ---------- 9. Stress by occupation, split by gender (box) ---------- */
function chartStressByOccGender(){
  const data = DATA.stress_by_occ_gender;
  const occs = Object.keys(data);
  const genders = Object.keys(GENDER_COLORS);
  const traces = genders.map(gnd => ({
    type: 'box',
    name: gnd,
    x: occs,
    lowerfence: occs.map(o => data[o][gnd] ? data[o][gnd].min : null),
    q1: occs.map(o => data[o][gnd] ? data[o][gnd].q1 : null),
    median: occs.map(o => data[o][gnd] ? data[o][gnd].median : null),
    q3: occs.map(o => data[o][gnd] ? data[o][gnd].q3 : null),
    upperfence: occs.map(o => data[o][gnd] ? data[o][gnd].max : null),
    marker: { color: GENDER_COLORS[gnd] },
    fillcolor: GENDER_COLORS[gnd],
    opacity: 0.75
  }));
  Plotly.newPlot('chart-occ-stress-box', traces, {
    ...baseLayout(),
    boxmode: 'group',
    margin: { t: 10, r: 16, l: 46, b: 90 },
    xaxis: { ...baseLayout().xaxis, tickangle: -35 },
    yaxis: { ...baseLayout().yaxis, title: 'Stress score' }
  }, config);
}

/* ---------- 10. Therapy history vs avg risk, by gender ---------- */
function chartTherapyRisk(){
  const rows = DATA.therapy_risk;
  const genders = [...new Set(rows.map(r => r.gender))];
  const cats = ['No', 'Yes'];
  const traces = genders.map(gnd => ({
    x: cats,
    y: cats.map(c => { const r = rows.find(r => r.therapy_history===c && r.gender===gnd); return r ? r.mental_health_risk : null; }),
    name: gnd, type: 'bar',
    marker: { color: GENDER_COLORS[gnd] }
  }));
  Plotly.newPlot('chart-therapy-risk', traces, {
    ...baseLayout(),
    barmode: 'group',
    xaxis: { ...baseLayout().xaxis, title: 'Therapy history' },
    yaxis: { ...baseLayout().yaxis, title: 'Avg mental health risk' }
  }, config);
}

/* ---------- 11. Social support vs stress/anxiety/depression ---------- */
function chartSocialSupport(){
  const d = DATA.social_support;
  const order = ['Weak','Moderate','Strong'];
  const idx = order.map(c => d.categories.indexOf(c));
  const traces = ['stress','anxiety','depression'].map(m => ({
    x: order,
    y: idx.map(i => d[m][i]),
    name: m.charAt(0).toUpperCase()+m.slice(1),
    type: 'bar',
    marker: { color: METRIC_COLORS[m] }
  }));
  Plotly.newPlot('chart-social-support', traces, {
    ...baseLayout(),
    barmode: 'group',
    xaxis: { ...baseLayout().xaxis, title: 'Social support' },
    yaxis: { ...baseLayout().yaxis, title: 'Avg score' }
  }, config);
}

/* ---------- 12. Exercise frequency vs stress/anxiety/depression ---------- */
function chartExerciseFreq(){
  const d = DATA.exercise_freq;
  const order = ['Never','Rarely','Sometimes','Regularly'];
  const idx = order.map(c => d.categories.indexOf(c));
  const traces = ['stress','anxiety','depression'].map(m => ({
    x: order,
    y: idx.map(i => d[m][i]),
    name: m.charAt(0).toUpperCase()+m.slice(1),
    type: 'bar',
    marker: { color: METRIC_COLORS[m] }
  }));
  Plotly.newPlot('chart-exercise-freq', traces, {
    ...baseLayout(),
    barmode: 'group',
    xaxis: { ...baseLayout().xaxis, title: 'Exercise frequency' },
    yaxis: { ...baseLayout().yaxis, title: 'Avg score' }
  }, config);
}

/* ---------- 13. Monthly trend of risk by gender ---------- */
function chartMonthlyTrend(highlightMonth){
  const rows = DATA.monthly_trend;
  const months = [...new Set(rows.map(r=>r.month))].sort();
  const genders = [...new Set(rows.map(r=>r.gender))];
  const hi = highlightMonth || months[months.length - 1];
  const hiIdx = months.indexOf(hi);

  const traces = genders.map(gnd => {
    const y = months.map(m => { const r = rows.find(r=>r.month===m && r.gender===gnd); return r ? r.mental_health_risk : null; });
    return {
      x: months,
      y,
      name: gnd, type: 'scatter', mode: 'lines+markers',
      line: { color: GENDER_COLORS[gnd], width: 2.5, shape: 'spline' },
      // bump up the marker at the highlighted month, keep the rest small
      marker: {
        size: months.map((m,i) => i === hiIdx ? 12 : 5),
        line: { color: '#FFFFFF', width: months.map((m,i) => i === hiIdx ? 2 : 0) }
      }
    };
  });

  // value label for each gender at the highlighted month
  const annotations = genders.map(gnd => {
    const r = rows.find(r => r.month === hi && r.gender === gnd);
    if (!r) return null;
    return {
      x: hi, y: r.mental_health_risk, yanchor: 'bottom', yshift: 10,
      text: r.mental_health_risk.toFixed(2),
      showarrow: false,
      font: { color: GENDER_COLORS[gnd], size: 11, family: 'IBM Plex Mono, monospace' }
    };
  }).filter(Boolean);

  Plotly.newPlot('chart-monthly-trend', traces, {
    ...baseLayout(),
    xaxis: { ...baseLayout().xaxis, title: 'Month', tickangle: -45 },
    yaxis: { ...baseLayout().yaxis, title: 'Avg mental health risk' },
    shapes: [{
      type: 'line', x0: hi, x1: hi, yref: 'paper', y0: 0, y1: 1,
      line: { color: COLORS.inkSoft, dash: 'dot', width: 1.2 }
    }],
    annotations
  }, config);
}

function setupMonthSelect(){
  const select = document.getElementById('month-select');
  const months = [...new Set(DATA.monthly_trend.map(r => r.month))].sort();
  select.innerHTML = months.map(m => `<option value="${m}">${m}</option>`).join('');
  select.value = months[months.length - 1]; // default to most recent month
  chartMonthlyTrend(select.value);
  select.addEventListener('change', () => chartMonthlyTrend(select.value));
}

/* ---------- Tabs ---------- */
function setupTabs(){
  const buttons = document.querySelectorAll('.tab-btn');
  const panels = document.querySelectorAll('.tab-panel');
  buttons.forEach(btn => {
    btn.addEventListener('click', () => {
      buttons.forEach(b => b.classList.remove('active'));
      panels.forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).classList.add('active');
      window.dispatchEvent(new Event('resize')); // let Plotly relayout hidden charts
    });
  });
}

/* ---------- Init ---------- */
document.addEventListener('DOMContentLoaded', () => {
  renderKPIs();
  setupTabs();

  setupAgeBandSelect();
  chartCountryPopulation();
  chartRiskWorkHours();
  chartAgeByGender();

  chartOccupationDist();
  setupOccupationSelect();
  chartHeatmap();
  chartGenderDist();
  chartStressByOccGender();

  chartTherapyRisk();
  chartSocialSupport();
  chartExerciseFreq();
  setupMonthSelect();
});
