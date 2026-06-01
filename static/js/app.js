/* ============================================
   SeismoVision — Dashboard Interactivity
   ============================================ */

// --- State ---
let map = null;
let eventsLayer = null;
let heatmapLayer = null;
let simulationLayer = null;
let simulationData = null; // year_summary from API

// --- Init ---
document.addEventListener('DOMContentLoaded', () => {
    initMap();
    setDefaultDates();
});

function setDefaultDates() {
    const today = new Date().toISOString().split('T')[0];
    document.getElementById('end-date').value = today;
}

// ============================================
// MAP
// ============================================

function initMap() {
    map = L.map('map', {
        center: [22.0, 78.0],
        zoom: 5,
        zoomControl: true,
    });

    // Dark tile layer
    L.tileLayer('https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png', {
        attribution: '&copy; <a href="https://carto.com/">CARTO</a> | Data: <a href="https://earthquake.usgs.gov">USGS</a>',
        subdomains: 'abcd',
        maxZoom: 18,
    }).addTo(map);

    // Bounding box rectangle (subtle)
    L.rectangle(
        [[2, 58], [40, 100]],
        {
            color: '#00d4ff',
            weight: 1,
            opacity: 0.25,
            fillOpacity: 0.02,
            dashArray: '8, 4',
        }
    ).addTo(map).bindPopup('Indian Subcontinent Monitoring Zone');

    // Initialize layer groups
    eventsLayer = L.layerGroup().addTo(map);
    heatmapLayer = L.layerGroup();
    simulationLayer = L.layerGroup();
}

function toggleLayer(name) {
    const checkbox = document.getElementById(`toggle-${name}`);
    const checked = checkbox.checked;

    if (name === 'events') {
        checked ? map.addLayer(eventsLayer) : map.removeLayer(eventsLayer);
    } else if (name === 'heatmap') {
        if (checked) {
            loadHeatmapData();
            map.addLayer(heatmapLayer);
        } else {
            map.removeLayer(heatmapLayer);
        }
    } else if (name === 'simulation') {
        if (checked) {
            loadSimulationMapData();
            map.addLayer(simulationLayer);
        } else {
            map.removeLayer(simulationLayer);
        }
    }
}

function magToColor(mag) {
    if (mag >= 7) return '#ff4757';
    if (mag >= 6) return '#ff6b6b';
    if (mag >= 5) return '#ffa657';
    if (mag >= 4) return '#e3b341';
    if (mag >= 3) return '#58a6ff';
    return '#8b949e';
}

function magToRadius(mag) {
    return Math.max(3, (mag - 1) * 2.5);
}

function renderEventsOnMap(geojson) {
    eventsLayer.clearLayers();

    if (!geojson || !geojson.features) return;

    geojson.features.forEach(f => {
        const [lng, lat] = f.geometry.coordinates;
        const p = f.properties;

        L.circleMarker([lat, lng], {
            radius: magToRadius(p.mag || 0),
            color: magToColor(p.mag || 0),
            fillColor: magToColor(p.mag || 0),
            fillOpacity: 0.5,
            weight: 1,
            opacity: 0.8,
        }).bindPopup(`
            <strong>M${p.mag || '?'}</strong><br>
            Depth: ${p.depth || '?'} km<br>
            ${p.place ? p.place + '<br>' : ''}
            ${p.time || ''}
        `).addTo(eventsLayer);
    });
}

function loadHeatmapData() {
    heatmapLayer.clearLayers();

    fetch('/api/map/heatmap')
        .then(r => r.json())
        .then(data => {
            if (data.status === 'no_data') {
                showToast('Run simulation first to see heatmap.', 'info');
                document.getElementById('toggle-heatmap').checked = false;
                return;
            }
            if (!data.features) return;

            data.features.forEach(f => {
                const [lng, lat] = f.geometry.coordinates;
                const p = f.properties;
                const size = Math.max(8, p.annual_rate * 600 + 6);

                L.circleMarker([lat, lng], {
                    radius: size,
                    color: 'transparent',
                    fillColor: riskToColor(p.risk_index),
                    fillOpacity: 0.55,
                    weight: 0,
                }).bindPopup(`
                    <strong>Risk Cell</strong><br>
                    Risk Index: ${p.risk_index}<br>
                    Annual Rate: ${p.annual_rate}<br>
                    Avg Mag: ${p.avg_mag} | Max: ${p.max_mag}<br>
                    Events: ${p.count_all}
                `).addTo(heatmapLayer);
            });
        });
}

function riskToColor(risk) {
    if (risk > 0.5) return '#ff4757';
    if (risk > 0.3) return '#ff6b6b';
    if (risk > 0.15) return '#ffa657';
    if (risk > 0.05) return '#e3b341';
    return '#58a6ff';
}

function loadSimulationMapData(year) {
    simulationLayer.clearLayers();

    let url = '/api/map/simulation';
    if (year) url += `?year=${year}`;

    fetch(url)
        .then(r => r.json())
        .then(data => {
            if (data.status === 'no_data') {
                showToast('Run simulation first to see projection.', 'info');
                document.getElementById('toggle-simulation').checked = false;
                return;
            }
            if (!data.features) return;

            data.features.forEach(f => {
                const [lng, lat] = f.geometry.coordinates;
                const p = f.properties;

                if (p.is_scenario) {
                    // Scenario event — big red marker
                    L.circleMarker([lat, lng], {
                        radius: 16,
                        color: '#ff4757',
                        fillColor: '#ff4757',
                        fillOpacity: 0.8,
                        weight: 3,
                    }).bindPopup(`
                        <strong style="color:#ff4757;">⚠️ SCENARIO EVENT</strong><br>
                        Magnitude: ${p.mag}<br>
                        Depth: ${p.depth} km<br>
                        Year: ${p.year}
                    `).addTo(simulationLayer);
                } else {
                    L.circleMarker([lat, lng], {
                        radius: magToRadius(p.mag),
                        color: magToColor(p.mag),
                        fillColor: magToColor(p.mag),
                        fillOpacity: 0.45,
                        weight: 1,
                    }).bindPopup(`
                        Mag: ${p.mag}<br>
                        Depth: ${p.depth || '?'} km<br>
                        Year: ${p.year}
                    `).addTo(simulationLayer);
                }
            });
        });
}

// ============================================
// DATA FETCHING
// ============================================

function fetchData() {
    const startDate = document.getElementById('start-date').value;
    const endDate = document.getElementById('end-date').value;
    const minMag = document.getElementById('min-mag').value;

    if (!startDate || !endDate) {
        showToast('Please select start and end dates.', 'error');
        return;
    }

    showLoading('Fetching earthquake data from USGS...');

    fetch('/api/fetch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            start_date: startDate,
            end_date: endDate,
            min_magnitude: parseFloat(minMag),
        }),
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            showToast(`✅ ${data.message}`, 'success');
            updateStats(data.stats);
            loadEventsOnMap();
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ Network error: ${err.message}`, 'error');
    });
}

function loadCSV() {
    showLoading('Loading CSV data...');

    fetch('/api/load_csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            showToast(`✅ ${data.message}`, 'success');
            updateStats(data.stats);
            loadEventsOnMap();
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ ${err.message}`, 'error');
    });
}

function loadEventsOnMap() {
    fetch('/api/data/events')
        .then(r => r.json())
        .then(data => {
            renderEventsOnMap(data);
        });
}

function updateStats(stats) {
    const grid = document.getElementById('stats-grid');
    grid.style.display = 'grid';

    document.getElementById('stat-total').textContent = stats.total_events?.toLocaleString() || '—';
    document.getElementById('stat-mag-range').textContent =
        stats.mag_min !== undefined ? `${stats.mag_min} – ${stats.mag_max}` : '—';
    document.getElementById('stat-depth-range').textContent =
        stats.depth_min !== undefined ? `${stats.depth_min} – ${stats.depth_max}` : '—';
    document.getElementById('stat-date-range').textContent =
        stats.date_min ? `${stats.date_min} → ${stats.date_max}` : '—';

    // Magnitude distribution
    if (stats.mag_distribution) {
        renderMagDistribution(stats.mag_distribution);
    }
}

function renderMagDistribution(dist) {
    const container = document.getElementById('mag-dist-container');
    const barsDiv = document.getElementById('mag-dist-bars');
    container.style.display = 'block';
    barsDiv.innerHTML = '';

    const values = Object.values(dist);
    const maxVal = Math.max(...values, 1);

    const colors = ['#8b949e', '#58a6ff', '#e3b341', '#ffa657', '#ff6b6b', '#ff4757', '#bc8cff'];

    Object.entries(dist).forEach(([label, count], i) => {
        const heightPct = (count / maxVal) * 100;
        const wrapper = document.createElement('div');
        wrapper.className = 'mag-bar-wrapper';

        const countEl = document.createElement('div');
        countEl.className = 'mag-bar-count';
        countEl.textContent = count.toLocaleString();

        const bar = document.createElement('div');
        bar.className = 'mag-bar';
        bar.style.height = '0%';
        bar.style.background = colors[i % colors.length];

        const labelEl = document.createElement('div');
        labelEl.className = 'mag-bar-label';
        labelEl.textContent = label;

        wrapper.appendChild(countEl);
        wrapper.appendChild(bar);
        wrapper.appendChild(labelEl);
        barsDiv.appendChild(wrapper);

        // Animate
        requestAnimationFrame(() => {
            setTimeout(() => {
                bar.style.height = `${Math.max(heightPct, 3)}%`;
            }, i * 80);
        });
    });
}

// ============================================
// MODEL TRAINING
// ============================================

function trainModels() {
    showLoading('Training ML models... This may take a minute.');

    fetch('/api/models/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            showToast('✅ All models trained!', 'success');
            renderModelResults(data.results, data.feature_importances);
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ ${err.message}`, 'error');
    });
}

function renderModelResults(results, importances) {
    const container = document.getElementById('model-results');
    container.style.display = 'block';

    const regressionCards = document.getElementById('model-cards');
    const classificationCards = document.getElementById('classification-cards');
    regressionCards.innerHTML = '';
    classificationCards.innerHTML = '';

    // Separate regression vs classification
    const regressionResults = results.filter(r => r.R2 !== undefined);
    const classificationResults = results.filter(r => r.accuracy !== undefined);

    // Find best regression model
    const bestR2 = regressionResults.length > 0 ?
        Math.max(...regressionResults.map(r => r.R2)) : -Infinity;

    regressionResults.sort((a, b) => b.R2 - a.R2);

    regressionResults.forEach(r => {
        const isBest = r.R2 === bestR2;
        const r2Pct = Math.max(0, r.R2 * 100);

        const card = document.createElement('div');
        card.className = `model-card${isBest ? ' model-card--best' : ''}`;
        card.innerHTML = `
            <div class="model-card-name">
                ${r.model}
                ${isBest ? '<span class="badge">BEST</span>' : ''}
            </div>
            <div class="model-metric">
                <span class="metric-label">R² Score</span>
                <span class="metric-value">${r.R2.toFixed(4)}</span>
            </div>
            <div class="model-metric">
                <span class="metric-label">RMSE</span>
                <span class="metric-value metric-value--rmse">${r.RMSE.toFixed(4)}</span>
            </div>
            <div class="r2-bar-container">
                <div class="r2-bar" style="width: 0%"></div>
            </div>
        `;
        regressionCards.appendChild(card);

        // Animate R² bar
        requestAnimationFrame(() => {
            setTimeout(() => {
                card.querySelector('.r2-bar').style.width = `${r2Pct}%`;
            }, 200);
        });
    });

    // Classification results
    if (classificationResults.length > 0) {
        document.getElementById('classification-title').style.display = 'block';
        classificationResults.forEach(r => {
            const card = document.createElement('div');
            card.className = 'model-card';
            card.innerHTML = `
                <div class="model-card-name">${r.model}</div>
                <div class="model-metric">
                    <span class="metric-label">Accuracy</span>
                    <span class="metric-value metric-value--acc">${(r.accuracy * 100).toFixed(1)}%</span>
                </div>
                <div class="model-metric">
                    <span class="metric-label">Balanced Acc</span>
                    <span class="metric-value metric-value--acc">${(r.balanced_accuracy * 100).toFixed(1)}%</span>
                </div>
                <div class="model-metric">
                    <span class="metric-label">Macro F1</span>
                    <span class="metric-value metric-value--f1">${r.macro_f1.toFixed(4)}</span>
                </div>
            `;
            classificationCards.appendChild(card);
        });
    }

    // Feature importances
    if (importances && Object.keys(importances).length > 0) {
        document.getElementById('importance-title').style.display = 'block';
        const impChart = document.getElementById('importance-chart');
        impChart.innerHTML = '';

        // Use first available model's importances
        const modelName = Object.keys(importances)[0];
        const imp = importances[modelName];
        const entries = Object.entries(imp).sort((a, b) => b[1] - a[1]);
        const maxImp = Math.max(...entries.map(e => e[1]), 0.01);

        entries.forEach(([feature, value], i) => {
            const pct = (value / maxImp) * 100;
            const wrapper = document.createElement('div');
            wrapper.className = 'importance-bar-wrapper';
            wrapper.innerHTML = `
                <span class="importance-label">${feature}</span>
                <div class="importance-bar-track">
                    <div class="importance-bar-fill" style="width: 0%">
                        <span class="importance-value">${(value * 100).toFixed(1)}%</span>
                    </div>
                </div>
            `;
            impChart.appendChild(wrapper);

            requestAnimationFrame(() => {
                setTimeout(() => {
                    wrapper.querySelector('.importance-bar-fill').style.width = `${pct}%`;
                }, i * 100);
            });
        });
    }
}

// ============================================
// PREDICTION
// ============================================

function setPreset(lat, lon, depth, nst) {
    document.getElementById('pred-lat').value = lat;
    document.getElementById('pred-lon').value = lon;
    document.getElementById('pred-depth').value = depth;
    document.getElementById('pred-nst').value = nst;
}

function predictMagnitude() {
    const lat = parseFloat(document.getElementById('pred-lat').value);
    const lon = parseFloat(document.getElementById('pred-lon').value);
    const depth = parseFloat(document.getElementById('pred-depth').value);
    const nst = parseFloat(document.getElementById('pred-nst').value);

    if (isNaN(lat) || isNaN(lon)) {
        showToast('Please enter valid coordinates.', 'error');
        return;
    }

    showLoading('Predicting...');

    fetch('/api/models/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            points: [{ Latitude: lat, Longitude: lon, Depth: depth, Nst: nst }],
        }),
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            renderPredictions(data.predictions);

            // Add prediction marker on map
            L.circleMarker([lat, lon], {
                radius: 10,
                color: '#bc8cff',
                fillColor: '#bc8cff',
                fillOpacity: 0.6,
                weight: 2,
            }).bindPopup(`<strong>Prediction Point</strong><br>Lat: ${lat}, Lon: ${lon}`).addTo(eventsLayer);
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ ${err.message}`, 'error');
    });
}

function renderPredictions(predictions) {
    const container = document.getElementById('prediction-results');
    container.style.display = 'grid';
    container.innerHTML = '';

    Object.entries(predictions).forEach(([model, values]) => {
        const card = document.createElement('div');
        card.className = 'prediction-card';

        const isCategory = model.toLowerCase().includes('category') || model.toLowerCase().includes('gnb');
        const displayValue = Array.isArray(values) ? values[0] : values;
        const valueClass = isCategory ? 'prediction-value prediction-value--category' : 'prediction-value';

        card.innerHTML = `
            <div class="prediction-model">${model}</div>
            <div class="${valueClass}">${typeof displayValue === 'number' ? displayValue.toFixed(2) : displayValue}</div>
        `;
        container.appendChild(card);
    });
}

// ============================================
// SIMULATION
// ============================================

function runSimulation() {
    const startYear = parseInt(document.getElementById('sim-start').value);
    const endYear = parseInt(document.getElementById('sim-end').value);

    if (startYear >= endYear) {
        showToast('End year must be after start year.', 'error');
        return;
    }

    showLoading('Running Monte Carlo simulation...');

    fetch('/api/simulation/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ start_year: startYear, end_year: endYear }),
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            showToast(`✅ ${data.message}`, 'success');
            simulationData = data;

            // Show timeline
            const timelineContainer = document.getElementById('timeline-container');
            timelineContainer.style.display = 'block';

            const slider = document.getElementById('year-slider');
            slider.min = startYear;
            slider.max = endYear;
            slider.value = startYear;
            onYearChange(startYear);

            // Show scenario section
            document.getElementById('scenario-section').style.display = 'block';

            // Enable heatmap & simulation layers
            document.getElementById('toggle-heatmap').checked = true;
            toggleLayer('heatmap');
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ ${err.message}`, 'error');
    });
}

function onYearChange(year) {
    document.getElementById('year-display').textContent = year;

    // Update year stats
    if (simulationData && simulationData.year_summary) {
        const yearData = simulationData.year_summary.find(y => y.year === parseInt(year));
        const statsDiv = document.getElementById('year-stats');

        if (yearData) {
            statsDiv.innerHTML = `
                <div class="year-stat">
                    <div class="year-stat-value">${yearData.count}</div>
                    <div class="year-stat-label">Events</div>
                </div>
                <div class="year-stat">
                    <div class="year-stat-value" style="color: var(--accent-orange)">${yearData.avg_mag}</div>
                    <div class="year-stat-label">Avg Magnitude</div>
                </div>
                <div class="year-stat">
                    <div class="year-stat-value" style="color: var(--accent-red)">${yearData.max_mag}</div>
                    <div class="year-stat-label">Max Magnitude</div>
                </div>
            `;
        }
    }

    // Update simulation map layer
    if (document.getElementById('toggle-simulation').checked) {
        loadSimulationMapData(year);
    }
}

function injectScenario() {
    const magMin = parseFloat(document.getElementById('sc-mag-min').value);
    const magMax = parseFloat(document.getElementById('sc-mag-max').value);
    const count = parseInt(document.getElementById('sc-count').value);

    showLoading('Injecting extreme scenario...');

    fetch('/api/simulation/scenario', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            mag_min: magMin,
            mag_max: magMax,
            num_events: count,
        }),
    })
    .then(r => r.json())
    .then(data => {
        hideLoading();
        if (data.status === 'ok') {
            showToast(`⚠️ ${data.message}`, 'info');

            const resultDiv = document.getElementById('scenario-result');
            resultDiv.innerHTML = data.scenarios.map(s => `
                <div class="scenario-event">
                    💥 <strong>Mw ${s.mag}</strong> — Year ${s.year}
                    | Lat: ${s.lat}° N, Lon: ${s.lon}° E
                    | Depth: ${s.depth} km
                </div>
            `).join('');

            // Enable simulation layer to show scenario
            document.getElementById('toggle-simulation').checked = true;
            toggleLayer('simulation');

            // Refresh simulation data (re-run the summary)
            fetch('/api/simulation/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    start_year: parseInt(document.getElementById('sim-start').value),
                    end_year: parseInt(document.getElementById('sim-end').value),
                }),
            })
            .then(r => r.json())
            .then(simData => {
                if (simData.status === 'ok') {
                    simulationData = simData;
                    onYearChange(document.getElementById('year-slider').value);
                }
            });
        } else {
            showToast(`❌ ${data.message}`, 'error');
        }
    })
    .catch(err => {
        hideLoading();
        showToast(`❌ ${err.message}`, 'error');
    });
}

// ============================================
// UI UTILITIES
// ============================================

function showLoading(text) {
    const overlay = document.getElementById('loading-overlay');
    document.getElementById('loading-text').textContent = text || 'Processing...';
    overlay.classList.add('active');
}

function hideLoading() {
    document.getElementById('loading-overlay').classList.remove('active');
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast toast--${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
        toast.classList.add('toast-out');
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}
