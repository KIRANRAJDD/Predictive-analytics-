// ApexForecast client orchestrator

document.addEventListener('DOMContentLoaded', () => {
    // Initializing Lucide Icons
    lucide.createIcons();

    // App State
    let currentRawData = null;
    let currentCleanedData = null;
    let activeDatasetInfo = null; // metadata
    let activeDatasetType = 'regression'; // 'regression' or 'time_series'
    let trainedModelResults = null;
    let chartInstance = null;

    // Elements
    const datasetSelector = document.getElementById('datasetSelector');
    const uploadTriggerBtn = document.getElementById('uploadTriggerBtn');
    const csvFileInput = document.getElementById('csvFileInput');
    const cleaningBadge = document.getElementById('cleaningBadge');
    
    // Preprocess Elements
    const imputeMethod = document.getElementById('imputeMethod');
    const outlierThreshold = document.getElementById('outlierThreshold');
    const outlierVal = document.getElementById('outlierVal');
    const applyCleanBtn = document.getElementById('applyCleanBtn');
    
    // Tab Elements (Config)
    const tabRegressionBtn = document.getElementById('tabRegressionBtn');
    const tabForecastBtn = document.getElementById('tabForecastBtn');
    const colSettingsContainer = document.getElementById('colSettingsContainer');
    const hyperparamsContainer = document.getElementById('hyperparamsContainer');
    const runModelBtn = document.getElementById('runModelBtn');
    
    // Navigation Tabs (Main Dashboard)
    const dashTabVis = document.getElementById('dashTabVis');
    const dashTabMetrics = document.getElementById('dashTabMetrics');
    const dashTabData = document.getElementById('dashTabData');
    const dashTabLearn = document.getElementById('dashTabLearn');
    
    const panelVisualization = document.getElementById('panelVisualization');
    const panelMetrics = document.getElementById('panelMetrics');
    const panelData = document.getElementById('panelData');
    const panelLearn = document.getElementById('panelLearn');
    const modelStatus = document.getElementById('modelStatus');

    // Quick Metrics
    const quickRMSE = document.getElementById('quickRMSE');
    const quickMAE = document.getElementById('quickMAE');
    const quickMAPE = document.getElementById('quickMAPE');
    const quickR2 = document.getElementById('quickR2');
    const quickMetricLabel = document.getElementById('quickMetricLabel');

    // Chart Canvas and Placeholder
    const predictionChartCanvas = document.getElementById('predictionChart');
    const chartPlaceholder = document.getElementById('chartPlaceholder');
    const chartTitle = document.getElementById('chartTitle');
    const chartSub = document.getElementById('chartSub');

    // Data Preview elements
    const downloadPredictionsBtn = document.getElementById('downloadPredictionsBtn');
    const statsContainer = document.getElementById('statsContainer');
    const tableHeader = document.getElementById('tableHeader');
    const tableBody = document.getElementById('tableBody');

    // --- Tab Navigation Setup ---
    const allTabs = [dashTabVis, dashTabMetrics, dashTabData, dashTabLearn];
    const allPanels = [panelVisualization, panelMetrics, panelData, panelLearn];

    function activateTab(tabBtn, targetPanel) {
        allTabs.forEach(t => t.classList.remove('active'));
        allPanels.forEach(p => p.classList.add('hidden'));
        
        tabBtn.classList.add('active');
        targetPanel.classList.remove('hidden');
    }

    dashTabVis.addEventListener('click', () => activateTab(dashTabVis, panelVisualization));
    dashTabMetrics.addEventListener('click', () => activateTab(dashTabMetrics, panelMetrics));
    dashTabData.addEventListener('click', () => activateTab(dashTabData, panelData));
    dashTabLearn.addEventListener('click', () => activateTab(dashTabLearn, panelLearn));

    // --- Outlier threshold slider display ---
    outlierThreshold.addEventListener('input', (e) => {
        outlierVal.textContent = parseFloat(e.target.value).toFixed(1);
    });

    // --- Initial Fetch: Preloaded Datasets Catalog ---
    async function loadDatasetCatalog() {
        try {
            const res = await fetch('/api/sample-datasets');
            const catalog = await res.json();
            
            // Populate select dropdown
            datasetSelector.innerHTML = '<option value="">-- Select Sample Dataset --</option>';
            for (const key in catalog) {
                const opt = document.createElement('option');
                opt.value = key;
                opt.textContent = catalog[key].name;
                datasetSelector.appendChild(opt);
            }
        } catch (err) {
            console.error('Failed to load sample dataset catalog:', err);
        }
    }
    loadDatasetCatalog();

    // --- Select Preloaded Dataset ---
    datasetSelector.addEventListener('change', async (e) => {
        const key = e.target.value;
        if (!key) return;
        
        setStatus('Loading sample dataset...', 'pulse-loader');
        try {
            const res = await fetch(`/api/load-sample/${key}`);
            if (!res.ok) throw new Error('Failed to load dataset');
            const payload = await res.json();
            
            handleNewDatasetLoaded(payload.data, payload.columns, payload.summary, payload.metadata);
            setStatus(`Loaded ${payload.metadata.name}`, '');
        } catch (err) {
            setStatus(`Error: ${err.message}`, 'text-red-400');
        }
    });

    // --- Upload Custom CSV File ---
    uploadTriggerBtn.addEventListener('click', () => csvFileInput.click());
    
    csvFileInput.addEventListener('change', async (e) => {
        const file = e.target.files[0];
        if (!file) return;
        
        setStatus(`Uploading ${file.name}...`, 'pulse-loader');
        
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const res = await fetch('/api/upload', {
                method: 'POST',
                body: formData
            });
            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Upload failed');
            }
            const payload = await res.json();
            
            // Reset dataset selector
            datasetSelector.value = '';
            
            // Map metadata for custom upload
            const meta = {
                name: file.name,
                description: `User-uploaded custom dataset: ${payload.shape[0]} rows, ${payload.shape[1]} columns.`,
                type: 'regression' // Default to regression, user can change config tabs
            };
            
            handleNewDatasetLoaded(payload.data, payload.columns, payload.summary, meta);
            setStatus(`Uploaded and parsed ${file.name}`, '');
        } catch (err) {
            setStatus(`Upload Error: ${err.message}`, 'text-red-400');
        }
    });

    // --- Core Dataset Loader Handlers ---
    function handleNewDatasetLoaded(data, columns, summary, meta) {
        currentRawData = data;
        currentCleanedData = null; // clear cleaning cache
        activeDatasetInfo = meta;
        trainedModelResults = null;
        
        cleaningBadge.classList.add('hidden');
        downloadPredictionsBtn.setAttribute('disabled', 'true');
        applyCleanBtn.removeAttribute('disabled');
        applyCleanBtn.classList.remove('bg-slate-800/50');
        applyCleanBtn.classList.add('bg-emerald-600', 'hover:bg-emerald-500', 'text-white');
        
        // Populate stats, preview tables
        renderDatasetStats(columns, summary);
        renderPreviewTable(data, columns);
        
        // Auto-configure training settings based on metadata guidelines
        configureModelSettings(columns, meta);
    }

    function setStatus(text, className) {
        modelStatus.textContent = text;
        modelStatus.className = `text-xs italic ${className}`;
    }

    // --- Render stats cards ---
    function renderDatasetStats(columns, summary) {
        statsContainer.innerHTML = '';
        columns.forEach(col => {
            const s = summary[col];
            const card = document.createElement('div');
            card.className = 'glass-card p-3 flex flex-col justify-between border-slate-800/50';
            
            let details = '';
            if (s.type === 'numeric') {
                details = `
                    <div class="text-[10px] text-slate-400 mt-1 flex flex-col">
                        <span>Range: ${parseFloat(s.min).toLocaleString()} - ${parseFloat(s.max).toLocaleString()}</span>
                        <span>Mean: ${parseFloat(s.mean).toFixed(1)}</span>
                    </div>
                `;
            } else {
                details = `
                    <div class="text-[10px] text-slate-400 mt-1 flex flex-col">
                        <span>Unique Values: ${s.unique_count}</span>
                    </div>
                `;
            }
            
            card.innerHTML = `
                <div class="flex items-start justify-between">
                    <span class="text-xs font-bold truncate max-w-[80%] text-slate-200" title="${col}">${col}</span>
                    <span class="text-[9px] px-1.5 py-0.5 rounded bg-slate-800 font-medium text-slate-400 uppercase">${s.type === 'numeric' ? 'Num' : 'Cat'}</span>
                </div>
                ${details}
                <div class="text-[9px] text-slate-500 border-t border-slate-800/30 pt-1 mt-1.5 flex justify-between">
                    <span>Missing Rows:</span>
                    <span class="${s.missing_count > 0 ? 'text-amber-500 font-bold' : 'text-slate-600'}">${s.missing_count}</span>
                </div>
            `;
            statsContainer.appendChild(card);
        });
    }

    // --- Render table grid preview ---
    function renderPreviewTable(data, columns) {
        tableHeader.innerHTML = '';
        tableBody.innerHTML = '';
        
        // Build Headers
        columns.forEach(col => {
            const th = document.createElement('th');
            th.className = 'p-3 font-semibold tracking-wider text-slate-400';
            th.textContent = col;
            tableHeader.appendChild(th);
        });
        
        // Show first 15 rows for preview
        const previewRows = data.slice(0, 15);
        previewRows.forEach(row => {
            const tr = document.createElement('tr');
            tr.className = 'hover:bg-slate-900/30 transition-colors';
            columns.forEach(col => {
                const td = document.createElement('td');
                td.className = 'p-3 border-b border-slate-800/40 truncate max-w-[200px]';
                const val = row[col];
                td.textContent = (val === null || val === undefined) ? '-' : val;
                if (val === null || val === undefined) {
                    td.className += ' text-amber-500/70 font-semibold italic';
                }
                tr.appendChild(td);
            });
            tableBody.appendChild(tr);
        });
        
        document.getElementById('dataPreviewSub').textContent = `Showing first ${previewRows.length} of ${data.length} records.`;
    }

    // --- Preprocess Dataset Button Action ---
    applyCleanBtn.addEventListener('click', async () => {
        if (!currentRawData) return;
        
        setStatus('Cleaning dataset...', 'pulse-loader');
        
        // Get all numeric columns for imputation
        const numericColumns = [];
        const firstRow = currentRawData[0];
        for (const col in firstRow) {
            // Assume numeric if type of non-null value is number
            const nonNullVal = currentRawData.find(r => r[col] !== null && r[col] !== undefined)?.[col];
            if (typeof nonNullVal === 'number') {
                numericColumns.push(col);
            }
        }
        
        // Read Scaling radio selection
        const scaleRadio = document.querySelector('input[name="scaleMethod"]:checked');
        const scaleVal = scaleRadio ? scaleRadio.value : 'none';
        
        const cleanPayload = {
            data: currentRawData,
            columns: numericColumns,
            impute_method: imputeMethod.value,
            outlier_threshold: parseFloat(outlierThreshold.value),
            scale_method: scaleVal === 'none' ? null : scaleVal
        };
        
        try {
            const res = await fetch('/api/clean', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(cleanPayload)
            });
            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Data cleaning API failed');
            }
            const payload = await res.json();
            currentCleanedData = payload.data;
            
            // Re-render table and stats summary using cleaned dataset
            const cols = Object.keys(payload.summary);
            renderDatasetStats(cols, payload.summary);
            renderPreviewTable(payload.data, cols);
            
            cleaningBadge.classList.remove('hidden');
            cleaningBadge.textContent = `Preprocessed (Filtered ${payload.removed_outliers} outliers)`;
            setStatus(`Data cleaned and configured (${payload.removed_outliers} outliers removed)`, '');
            
            runModelBtn.removeAttribute('disabled');
        } catch (err) {
            setStatus(`Cleaning Error: ${err.message}`, 'text-red-400');
        }
    });

    // --- Model Configuration Orchestrator ---
    function configureModelSettings(columns, meta) {
        // Toggle tabs based on inferred dataset type
        activeDatasetType = meta.type || 'regression';
        
        if (activeDatasetType === 'time_series') {
            activateModelTab('forecast');
        } else {
            activateModelTab('regression');
        }
        
        renderColumnSelectors(columns, meta);
        renderHyperparameters();
        
        // Enable Run Button if data is already clean (no null values check)
        const hasMissingValues = columns.some(col => {
            const nullCheck = currentRawData.some(r => r[col] === null || r[col] === undefined);
            return nullCheck;
        });
        
        if (!hasMissingValues) {
            // No need to force cleaning, can run immediately
            runModelBtn.removeAttribute('disabled');
        } else {
            // Need cleaning first
            runModelBtn.setAttribute('disabled', 'true');
            setStatus('Dataset contains missing values. Run preprocessing first.', 'text-amber-400');
        }
    }

    function activateModelTab(type) {
        if (type === 'regression') {
            tabRegressionBtn.className = 'py-1.5 text-xs font-semibold rounded-md transition-all bg-indigo-600 text-white shadow-sm';
            tabForecastBtn.className = 'py-1.5 text-xs font-semibold rounded-md transition-all text-slate-400 hover:text-slate-200';
            activeDatasetType = 'regression';
        } else {
            tabForecastBtn.className = 'py-1.5 text-xs font-semibold rounded-md transition-all bg-indigo-600 text-white shadow-sm';
            tabRegressionBtn.className = 'py-1.5 text-xs font-semibold rounded-md transition-all text-slate-400 hover:text-slate-200';
            activeDatasetType = 'time_series';
        }
        
        if (currentRawData) {
            const cols = Object.keys(currentRawData[0]);
            renderColumnSelectors(cols, activeDatasetInfo);
            renderHyperparameters();
        }
    }

    tabRegressionBtn.addEventListener('click', () => activateModelTab('regression'));
    tabForecastBtn.addEventListener('click', () => activateModelTab('forecast'));

    // --- Render Dropdowns for Columns ---
    function renderColumnSelectors(columns, meta) {
        colSettingsContainer.innerHTML = '';
        
        if (activeDatasetType === 'regression') {
            // Choose Target Column
            const targetSelectGroup = document.createElement('div');
            targetSelectGroup.className = 'flex flex-col gap-1.5';
            
            // Deduce a recommended target column if preset
            const presetTarget = meta.target_col || columns[columns.length - 1];
            
            let optionsHtml = '';
            columns.forEach(col => {
                optionsHtml += `<option value="${col}" ${col === presetTarget ? 'selected' : ''}>${col}</option>`;
            });
            
            targetSelectGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Target Variable (y)</label>
                <select id="targetColumn" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                    ${optionsHtml}
                </select>
            `;
            colSettingsContainer.appendChild(targetSelectGroup);
            
            // Choose Feature Checklist
            const featuresCheckGroup = document.createElement('div');
            featuresCheckGroup.className = 'flex flex-col gap-1.5';
            
            const presetFeatures = meta.feature_cols || columns.slice(0, columns.length - 1);
            
            let checklistHtml = '';
            columns.forEach(col => {
                // Don't list selected target as feature
                const isChecked = presetFeatures.includes(col) ? 'checked' : '';
                checklistHtml += `
                    <label class="flex items-center gap-2 text-xs text-slate-300 hover:text-slate-100 cursor-pointer py-1">
                        <input type="checkbox" name="featureCheckbox" value="${col}" ${isChecked} class="w-3.5 h-3.5 accent-indigo-500 rounded border-slate-700 bg-slate-900">
                        <span class="truncate">${col}</span>
                    </label>
                `;
            });
            
            featuresCheckGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400 mb-1">Feature Variables (X)</label>
                <div id="featuresList" class="bg-slate-950/40 border border-slate-800/80 rounded-lg p-3 max-h-[160px] overflow-y-auto flex flex-col gap-0.5">
                    ${checklistHtml}
                </div>
            `;
            colSettingsContainer.appendChild(featuresCheckGroup);
            
            // Update checkbox listeners to prevent selecting target as feature
            const targetSelect = document.getElementById('targetColumn');
            targetSelect.addEventListener('change', (e) => {
                const selectedTarget = e.target.value;
                const checkboxes = document.getElementsByName('featureCheckbox');
                checkboxes.forEach(cb => {
                    if (cb.value === selectedTarget) {
                        cb.checked = false;
                        cb.disabled = true;
                    } else {
                        cb.disabled = false;
                    }
                });
            });
            
            // Fire event initially
            targetSelect.dispatchEvent(new Event('change'));
            
        } else {
            // Time Series Configuration
            const timeColGroup = document.createElement('div');
            timeColGroup.className = 'flex flex-col gap-1.5';
            
            const presetTime = meta.time_col || columns[0];
            let timeOpts = '';
            columns.forEach(col => {
                timeOpts += `<option value="${col}" ${col === presetTime ? 'selected' : ''}>${col}</option>`;
            });
            
            timeColGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Date/Time Axis (x)</label>
                <select id="timeColumn" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                    ${timeOpts}
                </select>
            `;
            colSettingsContainer.appendChild(timeColGroup);
            
            const valueColGroup = document.createElement('div');
            valueColGroup.className = 'flex flex-col gap-1.5';
            
            const presetVal = meta.value_col || columns[1] || columns[columns.length - 1];
            let valOpts = '';
            columns.forEach(col => {
                valOpts += `<option value="${col}" ${col === presetVal ? 'selected' : ''}>${col}</option>`;
            });
            
            valueColGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Metric to Forecast (y)</label>
                <select id="valueColumn" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                    ${valOpts}
                </select>
            `;
            colSettingsContainer.appendChild(valueColGroup);
        }
    }

    // --- Render Hyperparameter Selectors ---
    function renderHyperparameters() {
        hyperparamsContainer.innerHTML = '';
        hyperparamsContainer.classList.remove('hidden');
        
        if (activeDatasetType === 'regression') {
            // Regression Model Choice
            const modelSelectGroup = document.createElement('div');
            modelSelectGroup.className = 'flex flex-col gap-1.5';
            
            modelSelectGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Regression Model</label>
                <select id="regressionModelType" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                    <option value="linear">Ordinary Linear Regression</option>
                    <option value="ridge">Ridge Regression (L2 Regularized)</option>
                    <option value="polynomial">Polynomial Regression</option>
                    <option value="random_forest">Random Forest Ensemble</option>
                </select>
            `;
            hyperparamsContainer.appendChild(modelSelectGroup);
            
            // Dynamic poly degree slider (only shown if Polynomial selected)
            const polySliders = document.createElement('div');
            polySliders.id = 'polyDegreeSettings';
            polySliders.className = 'hidden flex flex-col gap-1.5 mt-2';
            polySliders.innerHTML = `
                <div class="flex items-center justify-between">
                    <span class="text-xs font-semibold text-slate-400">Polynomial Degree</span>
                    <span id="polyDegreeVal" class="text-xs font-bold text-indigo-400">2</span>
                </div>
                <input type="range" id="polyDegree" min="1" max="5" step="1" value="2" class="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500">
            `;
            hyperparamsContainer.appendChild(polySliders);
            
            const regModelSelect = document.getElementById('regressionModelType');
            regModelSelect.addEventListener('change', (e) => {
                if (e.target.value === 'polynomial') {
                    polySliders.classList.remove('hidden');
                } else {
                    polySliders.classList.add('hidden');
                }
            });
            
            const polyRange = document.getElementById('polyDegree');
            polyRange.addEventListener('input', (e) => {
                document.getElementById('polyDegreeVal').textContent = e.target.value;
            });
            
        } else {
            // Forecasting Models Choice
            const forecastSelectGroup = document.createElement('div');
            forecastSelectGroup.className = 'flex flex-col gap-1.5';
            
            // Automatically detect default seasonality (if Monthly dataset -> 12, Daily -> 7)
            let defaultSeasonality = 12;
            if (activeDatasetInfo && activeDatasetInfo.file && activeDatasetInfo.file.includes('web_traffic')) {
                defaultSeasonality = 7;
            }
            
            forecastSelectGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Time-Series Algorithm</label>
                <select id="forecastModelType" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                    <option value="holt_winters">Holt-Winters Triple Smoothing</option>
                    <option value="holt_linear">Holt's Linear Trend (Double)</option>
                    <option value="ses">Simple Exponential Smoothing</option>
                    <option value="rolling_average">Moving Rolling Average</option>
                </select>
            `;
            hyperparamsContainer.appendChild(forecastSelectGroup);
            
            // Seasonality Period Input (only for Holt-Winters)
            const seasonPeriodGroup = document.createElement('div');
            seasonPeriodGroup.id = 'seasonPeriodConfig';
            seasonPeriodGroup.className = 'flex flex-col gap-1.5 mt-2';
            seasonPeriodGroup.innerHTML = `
                <label class="block text-xs font-semibold text-slate-400">Seasonal Periods (p)</label>
                <input type="number" id="seasonalPeriods" value="${defaultSeasonality}" min="2" max="365" class="w-full bg-slate-950/60 border border-slate-800/80 rounded-lg p-2 text-sm text-slate-200 outline-none focus:border-indigo-500/50">
                <span class="text-[10px] text-slate-500">e.g. 12 for Monthly (Annual cycles), 7 for Daily (Weekly cycles).</span>
            `;
            hyperparamsContainer.appendChild(seasonPeriodGroup);
            
            // Horizon Slider
            const horizonGroup = document.createElement('div');
            horizonGroup.className = 'flex flex-col gap-1.5 mt-2';
            
            let defaultHorizon = 12;
            if (defaultSeasonality === 7) {
                defaultHorizon = 30; // 30 days ahead for daily traffic
            }
            
            horizonGroup.innerHTML = `
                <div class="flex items-center justify-between">
                    <span class="text-xs font-semibold text-slate-400">Forecast Horizon (steps)</span>
                    <span id="horizonVal" class="text-xs font-bold text-indigo-400">${defaultHorizon}</span>
                </div>
                <input type="range" id="forecastHorizon" min="3" max="60" step="1" value="${defaultHorizon}" class="w-full h-1.5 bg-slate-800 rounded-lg appearance-none cursor-pointer accent-indigo-500">
            `;
            hyperparamsContainer.appendChild(horizonGroup);
            
            const horizonRange = document.getElementById('forecastHorizon');
            horizonRange.addEventListener('input', (e) => {
                document.getElementById('horizonVal').textContent = e.target.value;
            });
            
            const fcModelSelect = document.getElementById('forecastModelType');
            fcModelSelect.addEventListener('change', (e) => {
                if (e.target.value === 'holt_winters') {
                    seasonPeriodGroup.classList.remove('hidden');
                } else {
                    seasonPeriodGroup.classList.add('hidden');
                }
            });
        }
    }

    // --- Train & Forecast Button Action ---
    runModelBtn.addEventListener('click', async () => {
        const dataset = currentCleanedData || currentRawData;
        if (!dataset) return;
        
        setStatus('Training predictive model...', 'pulse-loader');
        
        let url = '';
        let payload = {};
        
        if (activeDatasetType === 'regression') {
            url = '/api/train-regression';
            
            const target = document.getElementById('targetColumn').value;
            const modelType = document.getElementById('regressionModelType').value;
            
            // Get selected features
            const features = [];
            const checkboxes = document.getElementsByName('featureCheckbox');
            checkboxes.forEach(cb => {
                if (cb.checked) features.push(cb.value);
            });
            
            if (features.length === 0) {
                setStatus('Select at least one feature column!', 'text-amber-500');
                return;
            }
            
            let polyDeg = 2;
            const polyDegInput = document.getElementById('polyDegree');
            if (polyDegInput) polyDeg = parseInt(polyDegInput.value);
            
            payload = {
                data: dataset,
                features: features,
                target: target,
                model_type: modelType,
                poly_degree: polyDeg,
                test_size: 0.2,
                random_state: 42
            };
        } else {
            url = '/api/train-forecast';
            
            const timeCol = document.getElementById('timeColumn').value;
            const valCol = document.getElementById('valueColumn').value;
            const modelType = document.getElementById('forecastModelType').value;
            const horizon = parseInt(document.getElementById('forecastHorizon').value);
            
            let sp = 12;
            const spInput = document.getElementById('seasonalPeriods');
            if (spInput) sp = parseInt(spInput.value);
            
            payload = {
                data: dataset,
                time_column: timeCol,
                value_column: valCol,
                model_type: modelType,
                seasonal_periods: sp,
                forecast_horizon: horizon,
                test_split: 0.2
            };
        }
        
        try {
            const res = await fetch(url, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            
            if (!res.ok) {
                const errData = await res.json();
                throw new Error(errData.detail || 'Model training failed');
            }
            
            trainedModelResults = await res.json();
            
            // Switch to visual display
            activateTab(dashTabVis, panelVisualization);
            
            // Populate metrics & graphics
            populateModelEvaluation(trainedModelResults);
            renderModelChart(trainedModelResults);
            
            // Enable download predictions
            downloadPredictionsBtn.removeAttribute('disabled');
            
            setStatus('Model training completed successfully!', 'text-emerald-400 font-semibold');
        } catch (err) {
            setStatus(`Training Error: ${err.message}`, 'text-red-400');
        }
    });

    // --- Populate Accuracy Metrics & Feature Importance ---
    function populateModelEvaluation(results) {
        // Quick Metrics
        const m = results.metrics_test;
        quickRMSE.textContent = parseFloat(m.RMSE).toLocaleString(undefined, { maximumFractionDigits: 2 });
        quickMAE.textContent = parseFloat(m.MAE).toLocaleString(undefined, { maximumFractionDigits: 2 });
        quickMAPE.textContent = parseFloat(m.MAPE).toFixed(2) + '%';
        
        if (activeDatasetType === 'regression') {
            quickMetricLabel.textContent = 'R² Coefficient';
            quickR2.textContent = parseFloat(m.R2).toFixed(4);
            quickR2.className = `text-lg font-bold font-['Space_Grotesk'] ${m.R2 > 0 ? 'text-indigo-400' : 'text-red-400'}`;
        } else {
            // Time series doesn't traditionally emphasize R2, but we calculated it.
            // Let's display parameter estimate or smoothing index instead
            quickMetricLabel.textContent = 'Smoothing (α)';
            const params = results.model_params;
            quickR2.textContent = params.alpha ? params.alpha.toFixed(2) : '-';
            quickR2.className = "text-lg font-bold font-['Space_Grotesk'] text-indigo-400";
        }

        // Full Metrics Panel
        document.getElementById('fullRMSE').textContent = parseFloat(m.RMSE).toLocaleString(undefined, { maximumFractionDigits: 4 });
        document.getElementById('fullMAE').textContent = parseFloat(m.MAE).toLocaleString(undefined, { maximumFractionDigits: 4 });
        document.getElementById('fullMAPE').textContent = parseFloat(m.MAPE).toFixed(4) + '%';
        document.getElementById('fullR2').textContent = parseFloat(m.R2).toFixed(5);
        document.getElementById('fullR2').className = `text-sm font-bold ${m.R2 > 0 ? 'text-indigo-400' : 'text-red-400'}`;

        // Importance Panel / Parameter coefficients
        const container = document.getElementById('importanceContainer');
        container.innerHTML = '';
        
        if (activeDatasetType === 'regression') {
            document.getElementById('importanceTitle').textContent = 'Feature Weights / Coefficients';
            
            // Horizontal Bar Chart for Feature Importances
            const imp = results.feature_importance;
            const sortedFeatures = Object.keys(imp).sort((a, b) => Math.abs(imp[b]) - Math.abs(imp[a]));
            
            const barWrapper = document.createElement('div');
            barWrapper.className = 'w-full flex flex-col gap-3.5';
            
            // Find max absolute coef for scaling
            const maxVal = Math.max(...Object.values(imp).map(Math.abs));
            
            sortedFeatures.forEach(feat => {
                const val = imp[feat];
                const absPct = maxVal > 0 ? (Math.abs(val) / maxVal) * 100 : 0;
                
                const barItem = document.createElement('div');
                barItem.className = 'flex flex-col gap-1.5';
                barItem.innerHTML = `
                    <div class="flex justify-between items-center text-xs">
                        <span class="text-slate-300 font-semibold truncate max-w-[70%]">${feat}</span>
                        <span class="font-mono text-slate-400">${val > 0 ? '+' : ''}${val.toFixed(3)}</span>
                    </div>
                    <div class="w-full bg-slate-900 rounded-full h-2 overflow-hidden border border-slate-800">
                        <div class="h-full rounded-full ${val > 0 ? 'bg-indigo-500' : 'bg-pink-500'}" style="width: ${absPct}%"></div>
                    </div>
                `;
                barWrapper.appendChild(barItem);
            });
            container.appendChild(barWrapper);
            
        } else {
            // Time Series Parameter Estimates
            document.getElementById('importanceTitle').textContent = 'Smoothing Parameters Fitted';
            const params = results.model_params;
            
            const cardGrid = document.createElement('div');
            cardGrid.className = 'grid grid-cols-1 gap-3 w-full';
            
            for (const key in params) {
                const label = key === 'alpha' ? 'Level (Alpha α)' : key === 'beta' ? 'Trend (Beta β)' : 'Seasonality (Gamma γ)';
                const desc = key === 'alpha' ? 'Controls the speed at which the level weight decays.' : key === 'beta' ? 'Controls trend adjustment weighting.' : 'Controls seasonality index adjustment.';
                const pct = params[key] * 100;
                
                const paramCard = document.createElement('div');
                paramCard.className = 'p-3 bg-slate-950/40 border border-slate-800/80 rounded-lg flex flex-col gap-2';
                paramCard.innerHTML = `
                    <div class="flex justify-between items-center">
                        <span class="text-xs font-semibold text-slate-200">${label}</span>
                        <span class="text-xs font-bold text-emerald-400">${params[key].toFixed(4)}</span>
                    </div>
                    <div class="w-full bg-slate-900 rounded-full h-1.5 overflow-hidden border border-slate-800">
                        <div class="h-full bg-emerald-500" style="width: ${pct}%"></div>
                    </div>
                    <p class="text-[9px] text-slate-500">${desc}</p>
                `;
                cardGrid.appendChild(paramCard);
            }
            container.appendChild(cardGrid);
        }
    }

    // --- Render interactive predictions Line Chart ---
    function renderModelChart(results) {
        chartPlaceholder.classList.add('hidden');
        
        if (chartInstance) {
            chartInstance.destroy();
        }

        const ctx = predictionChartCanvas.getContext('2d');
        let chartData = {};
        
        if (activeDatasetType === 'regression') {
            chartTitle.textContent = 'Actual vs. Regression Fitted Values';
            chartSub.textContent = 'Historical index points comparing ground truth vs. trained regression estimations.';
            
            const p = results.predictions;
            
            // Sort values chronologically or by index for linear plotting
            const sortedIndices = [...p.indices].sort((a,b) => a-b);
            const actualValues = sortedIndices.map(idx => p.actual[p.indices.indexOf(idx)]);
            const predictedValues = sortedIndices.map(idx => p.predicted[p.indices.indexOf(idx)]);
            
            // Distinguish train vs test points by splits
            const testIndices = results.test_indices;
            
            const validationPoints = sortedIndices.map(idx => {
                // Return prediction only if it belongs to test split
                return testIndices.includes(idx) ? p.predicted[p.indices.indexOf(idx)] : null;
            });
            
            const trainingPoints = sortedIndices.map(idx => {
                // Return prediction only if it belongs to train split
                return !testIndices.includes(idx) ? p.predicted[p.indices.indexOf(idx)] : null;
            });

            chartData = {
                labels: sortedIndices.map(i => `Index ${i}`),
                datasets: [
                    {
                        label: 'Actual Values',
                        data: actualValues,
                        borderColor: '#6366f1', // Indigo
                        backgroundColor: 'rgba(99, 102, 241, 0.1)',
                        borderWidth: 2,
                        pointRadius: 2.5,
                        tension: 0.1,
                        fill: false
                    },
                    {
                        label: 'Train Predictions',
                        data: trainingPoints,
                        borderColor: 'rgba(148, 163, 184, 0.45)', // Slate muted
                        borderWidth: 1.5,
                        pointRadius: 0,
                        tension: 0.1,
                        fill: false
                    },
                    {
                        label: 'Test Validation',
                        data: validationPoints,
                        borderColor: '#f59e0b', // Amber
                        backgroundColor: 'transparent',
                        borderWidth: 2.5,
                        pointRadius: 3.5,
                        tension: 0.1,
                        fill: false
                    }
                ]
            };
        } else {
            chartTitle.textContent = 'Trend Forecasting & Seasonal Extrapolation';
            chartSub.textContent = 'Historical series mapped alongside validation predictions and future horizon forecast.';
            
            const times = results.times;
            const futureTimes = results.future_times;
            const actual = results.actual;
            const splitIdx = results.split_index;
            
            // Fitted Train
            const fittedTrain = results.fitted_train; // length: splitIdx
            
            // Predictions Test
            const predTest = results.predictions_test; // length: actual.length - splitIdx
            
            // Forecast Future
            const fcFuture = results.forecast_future; // length: horizon
            
            // Assemble linear timeline
            const allLabels = [...times, ...futureTimes];
            
            // Actual series padding
            const actualPadding = [...actual, ...new Array(fcFuture.length).fill(null)];
            
            // Train Predictions aligned to training indices
            const trainSeries = [...fittedTrain, ...new Array(predTest.length + fcFuture.length).fill(null)];
            
            // Test Validation aligned to test indices
            const testSeries = [
                ...new Array(splitIdx).fill(null),
                ...predTest,
                ...new Array(fcFuture.length).fill(null)
            ];
            
            // Connect test series with train predictions for neat continuous charting
            if (splitIdx > 0) {
                testSeries[splitIdx - 1] = fittedTrain[splitIdx - 1];
            }
            
            // Future Forecast padded with nulls on historical axis
            const futureSeries = [
                ...new Array(actual.length - 1).fill(null),
                actual[actual.length - 1], // Start connecting exactly from the last actual value
                ...fcFuture
            ];

            chartData = {
                labels: allLabels,
                datasets: [
                    {
                        label: 'Actual Values',
                        data: actualPadding,
                        borderColor: '#6366f1', // Indigo
                        backgroundColor: 'transparent',
                        borderWidth: 2,
                        pointRadius: 2,
                        tension: 0.1
                    },
                    {
                        label: 'Train Predictions',
                        data: trainSeries,
                        borderColor: 'rgba(148, 163, 184, 0.45)', // Slate muted
                        borderWidth: 1.5,
                        pointRadius: 0,
                        tension: 0.1
                    },
                    {
                        label: 'Test Validation',
                        data: testSeries,
                        borderColor: '#f59e0b', // Amber
                        borderWidth: 2,
                        pointRadius: 2.5,
                        tension: 0.1
                    },
                    {
                        label: 'Future Forecast',
                        data: futureSeries,
                        borderColor: '#10b981', // Emerald
                        backgroundColor: 'transparent',
                        borderWidth: 2.5,
                        pointRadius: 3.5,
                        tension: 0.1
                    }
                ]
            };
        }

        // Draw Chart
        chartInstance = new Chart(ctx, {
            type: 'line',
            data: chartData,
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        display: false // We use our custom legend in HTML
                    },
                    tooltip: {
                        mode: 'index',
                        intersect: false,
                        padding: 10,
                        backgroundColor: 'rgba(15, 23, 42, 0.95)',
                        titleColor: '#e2e8f0',
                        bodyColor: '#cbd5e1',
                        borderColor: 'rgba(255,255,255,0.08)',
                        borderWidth: 1,
                        bodyFont: {
                            family: 'Plus Jakarta Sans'
                        },
                        titleFont: {
                            family: 'Space Grotesk',
                            weight: 'bold'
                        }
                    }
                },
                scales: {
                    x: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.03)',
                            drawTicks: false
                        },
                        ticks: {
                            color: '#64748b',
                            font: {
                                size: 10
                            },
                            maxTicksLimit: 12
                        }
                    },
                    y: {
                        grid: {
                            color: 'rgba(255, 255, 255, 0.03)',
                            drawTicks: false
                        },
                        ticks: {
                            color: '#64748b',
                            font: {
                                size: 10
                            }
                        }
                    }
                }
            }
        });
    }

    // --- Export CSV download generator ---
    downloadPredictionsBtn.addEventListener('click', () => {
        if (!trainedModelResults) return;
        
        let csvContent = "data:text/csv;charset=utf-8,";
        
        if (activeDatasetType === 'regression') {
            csvContent += "Index,Actual,Predicted,Split\n";
            const p = trainedModelResults.predictions;
            p.indices.forEach((idx, i) => {
                const split = trainedModelResults.test_indices.includes(idx) ? "Test" : "Train";
                csvContent += `${idx},${p.actual[i]},${p.predicted[i]},${split}\n`;
            });
        } else {
            csvContent += "Time,Actual,Predicted,Type\n";
            
            const times = trainedModelResults.times;
            const actual = trainedModelResults.actual;
            const splitIdx = trainedModelResults.split_index;
            const fitted = trainedModelResults.fitted_train;
            const testPred = trainedModelResults.predictions_test;
            const futureTimes = trainedModelResults.future_times;
            const fcFuture = trainedModelResults.forecast_future;
            
            // 1. Train Split
            for (let i = 0; i < splitIdx; i++) {
                csvContent += `${times[i]},${actual[i]},${fitted[i]},Train\n`;
            }
            
            // 2. Test Split
            for (let i = 0; i < testPred.length; i++) {
                const idx = splitIdx + i;
                csvContent += `${times[idx]},${actual[idx]},${testPred[i]},Test\n`;
            }
            
            // 3. Future Forecast
            for (let i = 0; i < fcFuture.length; i++) {
                csvContent += `${futureTimes[i]},,${fcFuture[i]},Forecast\n`;
            }
        }
        
        const encodedUri = encodeURI(csvContent);
        const link = document.createElement("a");
        link.setAttribute("href", encodedUri);
        link.setAttribute("download", `apexforecast_predictions_${activeDatasetInfo.name.replace(/\s+/g, '_').toLowerCase()}.csv`);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });
});
