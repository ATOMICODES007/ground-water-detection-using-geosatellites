let liveChart, predChart;

function initCharts() {
    // 1. Precipitation Bar Chart (Last 6 Months from GEE CHIRPS)
    const lCtx = document.getElementById('liveChart').getContext('2d');
    liveChart = new Chart(lCtx, {
        type: 'bar',
        data: {
            labels: [],
            datasets: [{
                label: 'Monthly Precipitation (mm)',
                backgroundColor: 'rgba(0, 210, 255, 0.4)',
                borderColor: '#00d2ff',
                borderWidth: 2,
                borderRadius: 5,
                data: []
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { labels: { color: 'white', font: { family: 'Inter', weight: '600' } } }
            },
            scales: {
                x: { ticks: { color: 'rgba(255,255,255,0.7)' }, grid: { display: false } },
                y: { ticks: { color: 'rgba(255,255,255,0.7)' }, grid: { color: 'rgba(255,255,255,0.05)' } }
            }
        }
    });

    // 2. Predicted Seasonal Depth Line Chart (Next 6 Months from XGBoost)
    const pCtx = document.getElementById('predChart').getContext('2d');
    predChart = new Chart(pCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Predicted Groundwater Depth (m)',
                borderColor: '#ef4444',
                backgroundColor: 'rgba(239, 68, 68, 0.1)',
                borderWidth: 3,
                tension: 0.4,
                fill: true,
                data: []
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: { labels: { color: 'white', font: { family: 'Inter', weight: '600' } } }
            },
            scales: {
                x: { ticks: { color: 'rgba(255,255,255,0.7)' }, grid: { display: false } },
                y: { 
                    ticks: { color: 'rgba(255,255,255,0.7)' }, 
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    title: { display: true, text: 'Depth to water level (meters)', color: 'rgba(255,255,255,0.7)' }
                }
            }
        }
    });
}

async function fetchPrediction(lat, lon) {
    const overlay = document.getElementById('loading-overlay');
    overlay.style.display = 'flex'; // Show loading screen

    try {
        const res = await fetch(`/api/predict?lat=${lat}&lon=${lon}`);
        if (!res.ok) {
            const errData = await res.json();
            alert(`Prediction Error: ${errData.error}`);
            overlay.style.display = 'none';
            return;
        }

        const d = await res.json();

        // 1. Update Gauge & Alert
        document.getElementById('psi-num').innerText = `${d.predicted_min.toFixed(1)} - ${d.predicted_max.toFixed(1)} m`;
        document.getElementById('psi-circle').style.borderColor = `var(--${d.level})`;
        document.getElementById('psi-status').innerText = d.status;
        document.getElementById('psi-status').style.color = `var(--${d.level})`;
        
        document.getElementById('decision-status').innerText = d.status;
        document.getElementById('decision-status').style.color = `var(--${d.level})`;
        document.getElementById('decision-desc').innerText = d.decision;

        // 1b. Show the reverse-geocoded location name
        if (d.place_name) {
            const badge = document.getElementById('location-badge');
            const locName = document.getElementById('loc-name');
            locName.innerText = d.place_name;
            badge.style.display = 'flex';
            badge.style.opacity = '0';
            badge.style.transform = 'translateY(4px)';
            requestAnimationFrame(() => {
                badge.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
                badge.style.opacity = '1';
                badge.style.transform = 'translateY(0)';
            });
        }

        // 2. Update GEE Telemetry Items
        document.getElementById('val-moisture').innerText = d.sensors.moisture;
        document.getElementById('val-ndvi').innerText = d.sensors.ndvi;
        document.getElementById('val-ndwi').innerText = d.sensors.ndwi;
        document.getElementById('val-precip-30').innerText = d.sensors.precip_30 + " mm";
        document.getElementById('val-precip-90').innerText = d.sensors.precip_90 + " mm";
        document.getElementById('val-precip-180').innerText = d.sensors.precip_180 + " mm";
        document.getElementById('val-elevation').innerText = d.sensors.elevation + " m";
        document.getElementById('val-slope').innerText = d.sensors.slope + " deg";
        document.getElementById('val-clay').innerText = d.sensors.clay + " %";
        document.getElementById('val-temp').innerText = d.sensors.temp + " K";
        document.getElementById('val-landcover').innerText = "IGBP Class " + d.sensors.landcover;
        
        const apiStatus = document.getElementById('val-api-status');
        apiStatus.innerText = d.gee_status;
        if (d.gee_status === 'ONLINE') {
            apiStatus.style.color = 'var(--green)';
        } else {
            apiStatus.style.color = 'var(--red)';
        }

        // 3. Update Precipitation Bar Chart
        liveChart.data.labels = d.monthly_labels;
        liveChart.data.datasets[0].data = d.monthly_precip;
        liveChart.update();

        // 4. Update Prediction Trend Line Chart
        predChart.data.labels = d.forecast.map(f => f.month);
        predChart.data.datasets[0].data = d.forecast.map(f => f.val);
        predChart.update();

        // 5. Update AI Subsurface Simulator & Planner
        updateSimulator(d.predicted_depth, d.sensors.clay, d.sensors.slope, d.sensors.moisture, d.level);

    } catch (err) {
        console.error("Fetch error:", err);
        alert("Server communication error. Make sure Flask is running.");
    } finally {
        overlay.style.display = 'none'; // Hide loading screen
    }
}

// Bind coordinate form submit
document.getElementById('coordinate-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const lat = document.getElementById('latitude').value;
    const lon = document.getElementById('longitude').value;
    fetchPrediction(lat, lon);
});

// Initialize
initCharts();

// Run initial prediction for default coordinates on load
const defaultLat = document.getElementById('latitude').value;
const defaultLon = document.getElementById('longitude').value;
fetchPrediction(defaultLat, defaultLon);


// --- AI SUBSURFACE SIMULATOR & ADVISORY GENERATOR ---
let simulatorAnimId = null;

function updateSimulator(depth, clay, slope, moisture, level) {
    // 1. Calculate agricultural sustainability metrics
    // Pumping budget scales inversely with clay density and depth
    const pumpLimit = Math.max(0.5, 12.0 - (depth * 0.25) - (clay * 0.08)).toFixed(1);
    
    // Infiltration recharge delay based on geological soil layers and terrain slope
    const rechargeDelay = Math.round(depth * (1.2 + clay * 0.15) * (1.0 + slope * 0.08));
    
    // Safety drilling margin: suggested depth to target unconfined water
    const targetDrill = Math.round(depth + 18.0);
    
    // Pumping cost surcharge scales with depth due to head/pressure requirements
    const energySurcharge = ((1.0 + Math.pow(depth / 10.0, 2)) * 100 - 100).toFixed(0);

    // Update DOM Planner panel elements
    document.getElementById('plan-pump-limit').innerText = pumpLimit + " hrs/day";
    document.getElementById('plan-recharge-delay').innerText = rechargeDelay + " days";
    document.getElementById('plan-drill-depth').innerText = targetDrill + " m";
    document.getElementById('plan-energy-surcharge').innerText = "+" + energySurcharge + "%";

    // 2. Crop advisory logic
    const cropTextEl = document.getElementById('plan-crop-text');
    const cropBadgesEl = document.getElementById('plan-crop-badges');
    cropBadgesEl.innerHTML = '';

    let crops = [];
    if (depth <= 10.0) {
        cropTextEl.innerText = "Aquifer water table is shallow and secure. Conditions are highly favorable for standard agricultural production. Crop rotation can include high-yield options.";
        crops = [
            { name: "Paddy Rice", type: "standard" },
            { name: "Sugarcane", type: "standard" },
            { name: "Wheat", type: "standard" },
            { name: "Vegetables", type: "standard" }
        ];
    } else if (depth <= 20.0) {
        cropTextEl.innerText = "Moderate water table depth detected. High water-use crops (Rice/Sugarcane) should be limited. Focus on semi-arid cereals and cash crops.";
        crops = [
            { name: "Maize", type: "standard" },
            { name: "Cotton", type: "warning" },
            { name: "Mustard", type: "standard" },
            { name: "Soybeans", type: "standard" }
        ];
    } else {
        cropTextEl.innerText = "CRITICAL: Severe aquifer drawdown detected. Strictly avoid water-heavy cultivation. Plant only drought-resistant dryland crops to prevent well failure.";
        crops = [
            { name: "Pearl Millet", type: "warning" },
            { name: "Sorghum", type: "warning" },
            { name: "Chickpeas", type: "warning" },
            { name: "Groundnuts", type: "warning" }
        ];
    }

    crops.forEach(c => {
        const badge = document.createElement('div');
        badge.className = `crop-badge ${c.type === 'warning' ? 'warning' : ''}`;
        badge.innerHTML = `<i class="fas ${c.type === 'warning' ? 'fa-triangle-exclamation' : 'fa-check'}"></i> ${c.name}`;
        cropBadgesEl.appendChild(badge);
    });

    // 3. Canvas Subsurface Graphics Rendering Loop
    const canvas = document.getElementById('subsurfaceCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    
    // Scale canvas to prevent blurry fonts on High-DPI screens
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * window.devicePixelRatio;
    canvas.height = rect.height * window.devicePixelRatio;
    ctx.scale(window.devicePixelRatio, window.devicePixelRatio);

    const width = rect.width;
    const height = rect.height;

    // Reset previous animation loop
    if (simulatorAnimId) {
        cancelAnimationFrame(simulatorAnimId);
    }

    let waveOffset = 0;
    
    function draw() {
        ctx.clearRect(0, 0, width, height);

        // Normalize heights for visualization
        const clayHeight = Math.max(25, Math.min(80, clay * 1.8));
        const waterTableY = 60 + Math.min(180, (depth / 50) * 180);

        // --- LAYER 1: Topsoil / Clay ---
        ctx.fillStyle = '#3e2516'; // Deep brown
        ctx.fillRect(0, 0, width, clayHeight);
        
        // Draw clay cracks if critical state
        if (level === 'red') {
            ctx.strokeStyle = '#24130a';
            ctx.lineWidth = 2;
            for (let x = 30; x < width; x += 50) {
                ctx.beginPath();
                ctx.moveTo(x, 0);
                ctx.lineTo(x + 4, clayHeight * 0.4);
                ctx.lineTo(x - 4, clayHeight * 0.8);
                ctx.stroke();
            }
        }

        // --- LAYER 2: Unsaturated Zone (Sandy Silt) ---
        ctx.fillStyle = '#bfa57a'; // Beige soil
        ctx.fillRect(0, clayHeight, width, waterTableY - clayHeight);

        // --- LAYER 3: Saturated Zone (Aquifer) ---
        ctx.fillStyle = level === 'red' ? '#273440' : '#112b47'; // Saturated dark slate
        ctx.fillRect(0, waterTableY, width, height - waterTableY);

        // --- Water Table Wave Animation ---
        ctx.beginPath();
        ctx.moveTo(0, waterTableY);
        for (let x = 0; x <= width; x += 10) {
            const y = waterTableY + Math.sin((x * 0.02) + waveOffset) * 4;
            ctx.lineTo(x, y);
        }
        ctx.lineTo(width, height);
        ctx.lineTo(0, height);
        ctx.closePath();
        
        let waterColor = 'rgba(0, 210, 255, 0.3)';
        if (level === 'yellow') waterColor = 'rgba(245, 158, 11, 0.2)';
        if (level === 'red') waterColor = 'rgba(239, 68, 68, 0.15)';
        
        ctx.fillStyle = waterColor;
        ctx.fill();

        // --- Draw Water Level Border Line ---
        ctx.strokeStyle = level === 'red' ? '#ef4444' : (level === 'yellow' ? '#f59e0b' : '#00d2ff');
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(0, waterTableY);
        for (let x = 0; x <= width; x += 10) {
            const y = waterTableY + Math.sin((x * 0.02) + waveOffset) * 4;
            ctx.lineTo(x, y);
        }
        ctx.stroke();

        // --- LAYER LABELS ---
        ctx.fillStyle = 'rgba(255,255,255,0.7)';
        ctx.font = 'bold 8.5px sans-serif';
        ctx.fillText("CLAY-RICH TOPSOIL LAYER", 15, clayHeight - 8);
        ctx.fillText("UNSATURATED GEOLOGICAL ZONE", 15, waterTableY - 12);
        
        ctx.fillStyle = level === 'red' ? '#f87171' : 'rgba(0, 210, 255, 0.95)';
        ctx.fillText(`WATER TABLE DEPTH: ~${depth.toFixed(1)}m`, 15, waterTableY + 18);

        // --- DRAW BOREWELL SHAFT & PIPELINE ---
        const pipeX = width - 60;
        const pipeBottomY = height - 25;

        // Draw Outer Well casing
        ctx.strokeStyle = 'rgba(255,255,255,0.2)';
        ctx.lineWidth = 6;
        ctx.beginPath();
        ctx.moveTo(pipeX, 20);
        ctx.lineTo(pipeX, pipeBottomY);
        ctx.stroke();

        // Inner suction pipe
        ctx.strokeStyle = '#94a3b8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(pipeX, 20);
        ctx.lineTo(pipeX, pipeBottomY - 8);
        ctx.stroke();

        // Draw Pump at head
        ctx.fillStyle = '#ef4444';
        ctx.fillRect(pipeX - 8, 12, 16, 12);
        ctx.fillStyle = 'white';
        ctx.font = 'bold 6.5px sans-serif';
        ctx.fillText("PUMP", pipeX - 9, 8);

        // Animate bubbles rising up pipe if water is available
        if (waterTableY < pipeBottomY) {
            ctx.fillStyle = '#00d2ff';
            const bubbleOffset = (waveOffset * 12) % (pipeBottomY - waterTableY);
            ctx.beginPath();
            ctx.arc(pipeX, pipeBottomY - 5 - bubbleOffset, 2, 0, Math.PI * 2);
            ctx.arc(pipeX, pipeBottomY - 18 - ((bubbleOffset + 12) % (pipeBottomY - waterTableY)), 2.5, 0, Math.PI * 2);
            ctx.fill();
        } else {
            // Well dry warnings
            ctx.fillStyle = '#ef4444';
            ctx.font = 'bold 9.5px sans-serif';
            ctx.fillText("AQUIFER SUCTION FAILURE", pipeX - 130, pipeBottomY - 10);
        }

        waveOffset += 0.04;
        simulatorAnimId = requestAnimationFrame(draw);
    }
    
    draw();
}