// ===============================
// UTILITY: CREATE GRADIENT
// ===============================
function createGradient(ctx, color1, color2) {
    const gradient = ctx.createLinearGradient(0, 0, 0, 300);
    gradient.addColorStop(0, color1);
    gradient.addColorStop(1, color2);
    return gradient;
}

// ===============================
// PSNR CHART (CYAN NEON)
// ===============================
function renderPSNRChart(labels, data) {
    const canvas = document.getElementById('psnrChart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const gradient = createGradient(ctx, 'rgba(0, 210, 255, 0.6)', 'rgba(0, 210, 255, 0.05)');

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'PSNR Score (Quality)',
                data: data,
                borderColor: '#00d2ff',
                backgroundColor: gradient,
                fill: true,
                tension: 0.4,
                borderWidth: 4,
                pointBackgroundColor: '#fff',
                pointBorderColor: '#00d2ff',
                pointRadius: 5,
                // --- HOVER POP EFFECTS ---
                pointHoverRadius: 10,
                pointHoverBackgroundColor: '#fff',
                pointHoverBorderWidth: 4,
                pointTransitionDuration: 300
            }]
        },
        options: {
            responsive: true,
            // --- DRAWING ANIMATION ---
            animation: {
                duration: 2000,
                easing: 'easeInOutQuart',
                delay: 500
            },
            scales: {
                y: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.08)' } },
                x: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.08)' } }
            },
            plugins: {
                legend: { labels: { color: 'white', font: { weight: 'bold' } } }
            }
        }
    });
}

// ===============================
// SSIM CHART (GREEN NEON)
// ===============================
function renderSSIMChart(labels, data) {
    const canvas = document.getElementById('ssimChart');
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const gradient = createGradient(ctx, 'rgba(0, 255, 157, 0.6)', 'rgba(0, 255, 157, 0.05)');

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'SSIM Score (Structure)',
                data: data,
                borderColor: '#00ff9d',
                backgroundColor: gradient,
                fill: true,
                tension: 0.4,
                borderWidth: 4,
                pointBackgroundColor: '#fff',
                pointBorderColor: '#00ff9d',
                pointRadius: 5,
                // --- HOVER POP EFFECTS ---
                pointHoverRadius: 10,
                pointHoverBackgroundColor: '#fff',
                pointHoverBorderWidth: 4,
                pointTransitionDuration: 300
            }]
        },
        options: {
            responsive: true,
            // --- DRAWING ANIMATION ---
            animation: {
                duration: 2000,
                easing: 'easeInOutQuart',
                delay: 800 // Staggered delay for variety
            },
            scales: {
                y: { min: 0, max: 1, ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.08)' } },
                x: { ticks: { color: 'white' }, grid: { color: 'rgba(255,255,255,0.08)' } }
            },
            plugins: {
                legend: { labels: { color: 'white', font: { weight: 'bold' } } }
            }
        }
    });
}