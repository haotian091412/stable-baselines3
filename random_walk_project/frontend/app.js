const API_BASE = '/api';

let currentTrajectory = null;
let trajectoryAnimation = null;
let isAnimating = false;
let currentDimension = 1;

document.addEventListener('DOMContentLoaded', () => {
    initializeTabs();
    initializeEventListeners();
    updateStatus();
    initializeCanvases();
});

function initializeCanvases() {
    setupTrajectoryCanvas();
    setupPolicyCanvas();
    setupComparisonCanvas();
}

function setupTrajectoryCanvas() {
    const canvas = document.getElementById('trajectoryCanvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 800;
    canvas.height = 400;
    
    drawEmptyCanvas(ctx, canvas);
}

function setupPolicyCanvas() {
    const canvas = document.getElementById('policyCanvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 800;
    canvas.height = 500;
    
    drawEmptyCanvas(ctx, canvas, '选择策略并点击"显示策略"');
}

function setupComparisonCanvas() {
    const canvas = document.getElementById('comparisonCanvas');
    const ctx = canvas.getContext('2d');
    
    canvas.width = 800;
    canvas.height = 500;
    
    drawEmptyCanvas(ctx, canvas, '选择对比策略并点击"运行对比"');
}

function drawEmptyCanvas(ctx, canvas, text = '运行 Episode 查看轨迹') {
    ctx.fillStyle = '#f8f9fa';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    ctx.fillStyle = '#999';
    ctx.font = '18px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(text, canvas.width / 2, canvas.height / 2);
}

function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-btn');
    const tabPanels = document.querySelectorAll('.tab-panel');
    
    tabButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabName = btn.dataset.tab;
            
            tabButtons.forEach(b => b.classList.remove('active'));
            tabPanels.forEach(p => p.classList.remove('active'));
            
            btn.classList.add('active');
            document.getElementById(`${tabName}-tab`).classList.add('active');
        });
    });
}

function initializeEventListeners() {
    document.getElementById('applyConfig').addEventListener('click', applyConfig);
    document.getElementById('trainDP').addEventListener('click', () => trainModel('dp'));
    document.getElementById('trainDQN').addEventListener('click', () => trainModel('dqn'));
    document.getElementById('trainA2C').addEventListener('click', () => trainModel('a2c'));
    
    document.getElementById('runEpisode').addEventListener('click', runEpisode);
    document.getElementById('playTrajectory').addEventListener('click', playTrajectory);
    document.getElementById('resetTrajectory').addEventListener('click', resetTrajectory);
    
    document.getElementById('showPolicy').addEventListener('click', showPolicy);
    document.getElementById('runComparison').addEventListener('click', runComparison);
    
    document.getElementById('dimension').addEventListener('change', updateLegend);
}

function updateLegend() {
    const dim = parseInt(document.getElementById('dimension').value);
    const legend1d = document.getElementById('policyLegend1D');
    const legend2d = document.getElementById('policyLegend2D');
    
    if (dim === 1) {
        legend1d.style.display = 'flex';
        legend2d.style.display = 'none';
    } else {
        legend1d.style.display = 'none';
        legend2d.style.display = 'flex';
    }
}

async function apiFetch(endpoint, options = {}) {
    const url = `${API_BASE}${endpoint}`;
    const response = await fetch(url, {
        headers: {
            'Content-Type': 'application/json',
        },
        ...options,
        body: options.body ? JSON.stringify(options.body) : undefined,
    });
    
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.error || `API Error: ${response.status}`);
    }
    
    return response.json();
}

async function applyConfig() {
    const config = {
        dimension: parseInt(document.getElementById('dimension').value),
        noise_scale: parseFloat(document.getElementById('noise_scale').value),
        max_steps: parseInt(document.getElementById('max_steps').value),
        goal_threshold: parseFloat(document.getElementById('goal_threshold').value),
        reward_goal: parseFloat(document.getElementById('reward_goal').value),
        reward_step: parseFloat(document.getElementById('reward_step').value),
    };
    
    try {
        await apiFetch('/config', {
            method: 'POST',
            body: config,
        });
        
        currentDimension = config.dimension;
        updateLegend();
        showStatus('配置已应用', 'success');
        await updateStatus();
    } catch (error) {
        showStatus(`配置失败: ${error.message}`, 'error');
    }
}

async function trainModel(modelType) {
    const buttons = {
        'dp': document.getElementById('trainDP'),
        'dqn': document.getElementById('trainDQN'),
        'a2c': document.getElementById('trainA2C'),
    };
    
    const btn = buttons[modelType];
    const originalText = btn.textContent;
    
    btn.disabled = true;
    btn.textContent = '训练中...';
    showStatus(`正在训练 ${modelType.toUpperCase()} 模型...`, 'info');
    
    try {
        let endpoint, body;
        
        if (modelType === 'dp') {
            endpoint = '/train/dp';
            body = {
                gamma: 0.99,
                grid_size: 41,
                tol: 1e-6,
                max_iterations: 1000,
            };
        } else {
            endpoint = `/train/${modelType}`;
            body = {
                total_timesteps: parseInt(document.getElementById('training_timesteps').value),
                learning_rate: modelType === 'dqn' ? 1e-4 : 7e-4,
                gamma: 0.99,
            };
        }
        
        const result = await apiFetch(endpoint, {
            method: 'POST',
            body: body,
        });
        
        if (result.evaluation) {
            showStatus(
                `${modelType.toUpperCase()} 训练完成! 平均奖励: ${result.evaluation.mean_reward.toFixed(2)}, 成功率: ${(result.evaluation.success_rate * 100).toFixed(1)}%`,
                'success'
            );
        } else {
            showStatus(`${modelType.toUpperCase()} 训练完成!`, 'success');
        }
        
        await updateStatus();
    } catch (error) {
        showStatus(`训练失败: ${error.message}`, 'error');
        console.error(error);
    } finally {
        btn.disabled = false;
        btn.textContent = originalText;
    }
}

async function updateStatus() {
    try {
        const status = await apiFetch('/status');
        
        updateStatusDot('dp', status.dp_trained);
        updateStatusDot('dqn', status.dqn_trained);
        updateStatusDot('a2c', status.a2c_trained);
    } catch (error) {
        console.error('Failed to get status:', error);
    }
}

function updateStatusDot(model, trained) {
    const dot = document.getElementById(`${model}Status`);
    const text = document.getElementById(`${model}StatusText`);
    
    if (trained) {
        dot.classList.add('trained');
        text.textContent = '已训练';
    } else {
        dot.classList.remove('trained');
        text.textContent = '未训练';
    }
}

async function runEpisode() {
    const policyType = document.getElementById('trajectoryPolicy').value;
    
    try {
        showStatus(`正在使用 ${policyType.toUpperCase()} 策略运行 Episode...`, 'info');
        
        currentTrajectory = await apiFetch(`/run/${policyType}`, {
            method: 'POST',
            body: {
                max_steps: parseInt(document.getElementById('max_steps').value),
            },
        });
        
        document.getElementById('totalReward').textContent = currentTrajectory.total_reward.toFixed(2);
        document.getElementById('episodeSteps').textContent = currentTrajectory.steps;
        document.getElementById('episodeSuccess').textContent = currentTrajectory.success ? '是' : '否';
        
        drawTrajectory(currentTrajectory);
        showStatus('Episode 完成!', 'success');
    } catch (error) {
        showStatus(`运行失败: ${error.message}`, 'error');
    }
}

function drawTrajectory(trajectoryData) {
    const canvas = document.getElementById('trajectoryCanvas');
    const ctx = canvas.getContext('2d');
    
    ctx.fillStyle = '#f8f9fa';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    const padding = 50;
    const drawWidth = canvas.width - 2 * padding;
    const drawHeight = canvas.height - 2 * padding;
    
    const bounds = trajectoryData.bounds;
    const start = trajectoryData.start;
    const goal = trajectoryData.goal;
    const trajectory = trajectoryData.trajectory;
    
    if (currentDimension === 1) {
        draw1DTrajectory(ctx, canvas, padding, drawWidth, drawHeight, bounds, start, goal, trajectory);
    } else {
        draw2DTrajectory(ctx, canvas, padding, drawWidth, drawHeight, bounds, start, goal, trajectory);
    }
}

function draw1DTrajectory(ctx, canvas, padding, drawWidth, drawHeight, bounds, start, goal, trajectory) {
    const xScale = drawWidth / (bounds[1] - bounds[0]);
    const centerY = padding + drawHeight / 2;
    
    ctx.strokeStyle = '#ccc';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padding, centerY);
    ctx.lineTo(canvas.width - padding, centerY);
    ctx.stroke();
    
    ctx.strokeStyle = '#999';
    ctx.lineWidth = 1;
    for (let x = bounds[0]; x <= bounds[1]; x += 2) {
        const screenX = padding + (x - bounds[0]) * xScale;
        ctx.beginPath();
        ctx.moveTo(screenX, centerY - 10);
        ctx.lineTo(screenX, centerY + 10);
        ctx.stroke();
        
        ctx.fillStyle = '#666';
        ctx.font = '12px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(x.toFixed(0), screenX, centerY + 25);
    }
    
    const startX = padding + (start[0] - bounds[0]) * xScale;
    ctx.fillStyle = '#28a745';
    ctx.beginPath();
    ctx.arc(startX, centerY - 30, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#666';
    ctx.font = '12px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('起点', startX, centerY - 45);
    
    const goalX = padding + (goal[0] - bounds[0]) * xScale;
    ctx.fillStyle = '#ff6b6b';
    ctx.beginPath();
    ctx.arc(goalX, centerY - 30, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#666';
    ctx.fillText('目标', goalX, centerY - 45);
    
    if (trajectory && trajectory.length > 0) {
        ctx.strokeStyle = '#667eea';
        ctx.lineWidth = 3;
        ctx.beginPath();
        
        const timeScale = drawHeight / 2 / Math.max(trajectory.length - 1, 100);
        
        trajectory.forEach((point, i) => {
            const x = padding + (point[0] - bounds[0]) * xScale;
            const y = centerY + (i - trajectory.length / 2) * timeScale;
            
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        });
        ctx.stroke();
        
        trajectory.forEach((point, i) => {
            const x = padding + (point[0] - bounds[0]) * xScale;
            const y = centerY + (i - trajectory.length / 2) * timeScale;
            
            const alpha = i / trajectory.length;
            ctx.fillStyle = `rgba(102, 126, 234, ${0.3 + alpha * 0.7})`;
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
        });
    }
}

function draw2DTrajectory(ctx, canvas, padding, drawWidth, drawHeight, bounds, start, goal, trajectory) {
    const xScale = drawWidth / (bounds[1] - bounds[0]);
    const yScale = drawHeight / (bounds[1] - bounds[0]);
    
    ctx.strokeStyle = '#eee';
    ctx.lineWidth = 1;
    for (let x = bounds[0]; x <= bounds[1]; x += 2) {
        const screenX = padding + (x - bounds[0]) * xScale;
        ctx.beginPath();
        ctx.moveTo(screenX, padding);
        ctx.lineTo(screenX, canvas.height - padding);
        ctx.stroke();
    }
    for (let y = bounds[0]; y <= bounds[1]; y += 2) {
        const screenY = padding + (y - bounds[0]) * yScale;
        ctx.beginPath();
        ctx.moveTo(padding, screenY);
        ctx.lineTo(canvas.width - padding, screenY);
        ctx.stroke();
    }
    
    const startX = padding + (start[0] - bounds[0]) * xScale;
    const startY = padding + (start[1] - bounds[0]) * yScale;
    ctx.fillStyle = '#28a745';
    ctx.beginPath();
    ctx.arc(startX, startY, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.font = 'bold 12px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('S', startX, startY);
    
    const goalX = padding + (goal[0] - bounds[0]) * xScale;
    const goalY = padding + (goal[1] - bounds[0]) * yScale;
    ctx.fillStyle = '#ff6b6b';
    ctx.beginPath();
    ctx.arc(goalX, goalY, 12, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#fff';
    ctx.fillText('G', goalX, goalY);
    
    if (trajectory && trajectory.length > 0) {
        ctx.strokeStyle = '#667eea';
        ctx.lineWidth = 2;
        ctx.beginPath();
        
        trajectory.forEach((point, i) => {
            const x = padding + (point[0] - bounds[0]) * xScale;
            const y = padding + (point[1] - bounds[0]) * yScale;
            
            if (i === 0) {
                ctx.moveTo(x, y);
            } else {
                ctx.lineTo(x, y);
            }
        });
        ctx.stroke();
        
        trajectory.forEach((point, i) => {
            const x = padding + (point[0] - bounds[0]) * xScale;
            const y = padding + (point[1] - bounds[0]) * yScale;
            
            const alpha = i / trajectory.length;
            ctx.fillStyle = `rgba(102, 126, 234, ${0.5 + alpha * 0.5})`;
            ctx.beginPath();
            ctx.arc(x, y, 4, 0, Math.PI * 2);
            ctx.fill();
        });
        
        if (trajectory.length > 1) {
            const lastPoint = trajectory[trajectory.length - 1];
            const lastX = padding + (lastPoint[0] - bounds[0]) * xScale;
            const lastY = padding + (lastPoint[1] - bounds[0]) * yScale;
            
            ctx.fillStyle = '#764ba2';
            ctx.beginPath();
            ctx.arc(lastX, lastY, 8, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 10px -apple-system, sans-serif';
            ctx.fillText('E', lastX, lastY);
        }
    }
    
    ctx.fillStyle = '#666';
    ctx.font = '11px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('X', canvas.width / 2, canvas.height - padding / 2);
    ctx.save();
    ctx.translate(padding / 2, canvas.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Y', 0, 0);
    ctx.restore();
}

function playTrajectory() {
    if (!currentTrajectory || !currentTrajectory.trajectory) {
        showStatus('请先运行 Episode', 'error');
        return;
    }
    
    if (isAnimating) {
        isAnimating = false;
        return;
    }
    
    isAnimating = true;
    let currentStep = 0;
    const trajectory = currentTrajectory.trajectory;
    
    const canvas = document.getElementById('trajectoryCanvas');
    const ctx = canvas.getContext('2d');
    const padding = 50;
    const drawWidth = canvas.width - 2 * padding;
    const drawHeight = canvas.height - 2 * padding;
    const bounds = currentTrajectory.bounds;
    
    function animate() {
        if (!isAnimating || currentStep >= trajectory.length) {
            isAnimating = false;
            return;
        }
        
        ctx.fillStyle = '#f8f9fa';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        
        if (currentDimension === 1) {
            const xScale = drawWidth / (bounds[1] - bounds[0]);
            const centerY = padding + drawHeight / 2;
            
            ctx.strokeStyle = '#ccc';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(padding, centerY);
            ctx.lineTo(canvas.width - padding, centerY);
            ctx.stroke();
            
            const start = currentTrajectory.start;
            const goal = currentTrajectory.goal;
            
            const startX = padding + (start[0] - bounds[0]) * xScale;
            ctx.fillStyle = '#28a745';
            ctx.beginPath();
            ctx.arc(startX, centerY - 30, 10, 0, Math.PI * 2);
            ctx.fill();
            
            const goalX = padding + (goal[0] - bounds[0]) * xScale;
            ctx.fillStyle = '#ff6b6b';
            ctx.beginPath();
            ctx.arc(goalX, centerY - 30, 10, 0, Math.PI * 2);
            ctx.fill();
            
            if (currentStep > 0) {
                ctx.strokeStyle = '#667eea';
                ctx.lineWidth = 3;
                ctx.beginPath();
                
                const timeScale = drawHeight / 2 / Math.max(trajectory.length - 1, 100);
                
                for (let i = 0; i <= currentStep; i++) {
                    const x = padding + (trajectory[i][0] - bounds[0]) * xScale;
                    const y = centerY + (i - trajectory.length / 2) * timeScale;
                    
                    if (i === 0) {
                        ctx.moveTo(x, y);
                    } else {
                        ctx.lineTo(x, y);
                    }
                }
                ctx.stroke();
            }
            
            const currentPoint = trajectory[currentStep];
            const currentX = padding + (currentPoint[0] - bounds[0]) * xScale;
            const timeScale = drawHeight / 2 / Math.max(trajectory.length - 1, 100);
            const currentY = centerY + (currentStep - trajectory.length / 2) * timeScale;
            
            ctx.fillStyle = '#764ba2';
            ctx.beginPath();
            ctx.arc(currentX, currentY, 10, 0, Math.PI * 2);
            ctx.fill();
        } else {
            const xScale = drawWidth / (bounds[1] - bounds[0]);
            const yScale = drawHeight / (bounds[1] - bounds[0]);
            
            const start = currentTrajectory.start;
            const goal = currentTrajectory.goal;
            
            const startX = padding + (start[0] - bounds[0]) * xScale;
            const startY = padding + (start[1] - bounds[0]) * yScale;
            ctx.fillStyle = '#28a745';
            ctx.beginPath();
            ctx.arc(startX, startY, 12, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.font = 'bold 12px -apple-system, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('S', startX, startY);
            
            const goalX = padding + (goal[0] - bounds[0]) * xScale;
            const goalY = padding + (goal[1] - bounds[0]) * yScale;
            ctx.fillStyle = '#ff6b6b';
            ctx.beginPath();
            ctx.arc(goalX, goalY, 12, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = '#fff';
            ctx.fillText('G', goalX, goalY);
            
            if (currentStep > 0) {
                ctx.strokeStyle = '#667eea';
                ctx.lineWidth = 2;
                ctx.beginPath();
                
                for (let i = 0; i <= currentStep; i++) {
                    const x = padding + (trajectory[i][0] - bounds[0]) * xScale;
                    const y = padding + (trajectory[i][1] - bounds[0]) * yScale;
                    
                    if (i === 0) {
                        ctx.moveTo(x, y);
                    } else {
                        ctx.lineTo(x, y);
                    }
                }
                ctx.stroke();
            }
            
            const currentPoint = trajectory[currentStep];
            const currentX = padding + (currentPoint[0] - bounds[0]) * xScale;
            const currentY = padding + (currentPoint[1] - bounds[0]) * yScale;
            
            ctx.fillStyle = '#764ba2';
            ctx.beginPath();
            ctx.arc(currentX, currentY, 10, 0, Math.PI * 2);
            ctx.fill();
        }
        
        currentStep++;
        setTimeout(animate, 100);
    }
    
    animate();
}

function resetTrajectory() {
    currentTrajectory = null;
    isAnimating = false;
    
    document.getElementById('totalReward').textContent = '-';
    document.getElementById('episodeSteps').textContent = '-';
    document.getElementById('episodeSuccess').textContent = '-';
    
    setupTrajectoryCanvas();
}

async function showPolicy() {
    const policyType = document.getElementById('policyType').value;
    
    try {
        showStatus(`正在获取 ${policyType.toUpperCase()} 策略...`, 'info');
        
        const policyData = await apiFetch(`/policy/${policyType}`);
        
        drawPolicy(policyData);
        showStatus('策略显示完成!', 'success');
    } catch (error) {
        showStatus(`获取策略失败: ${error.message}`, 'error');
    }
}

function drawPolicy(policyData) {
    const canvas = document.getElementById('policyCanvas');
    const ctx = canvas.getContext('2d');
    
    ctx.fillStyle = '#f8f9fa';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    const padding = 50;
    const drawWidth = canvas.width - 2 * padding;
    const drawHeight = canvas.height - 2 * padding;
    
    if (policyData.dimension === 1) {
        draw1DPolicy(ctx, canvas, padding, drawWidth, drawHeight, policyData);
    } else {
        draw2DPolicy(ctx, canvas, padding, drawWidth, drawHeight, policyData);
    }
}

function draw1DPolicy(ctx, canvas, padding, drawWidth, drawHeight, policyData) {
    const x = policyData.x;
    const policy = policyData.policy;
    const valueFunc = policyData.value_function;
    
    const xScale = drawWidth / (x.length - 1);
    const centerY = padding + drawHeight / 3;
    const valueY = padding + drawHeight * 0.7;
    
    ctx.font = '14px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillStyle = '#333';
    ctx.fillText('策略函数 (动作分布)', canvas.width / 2, padding / 2);
    
    const colors = ['#ff6b6b', '#4ecdc4'];
    const labels = ['← 左', '→ 右'];
    
    x.forEach((val, i) => {
        const screenX = padding + i * xScale;
        const action = policy[i];
        
        ctx.fillStyle = colors[action];
        ctx.fillRect(screenX - xScale / 2 + 1, centerY - 60, xScale - 2, 120);
        
        ctx.fillStyle = '#fff';
        ctx.font = '10px -apple-system, sans-serif';
        ctx.fillText(labels[action], screenX, centerY);
    });
    
    ctx.fillStyle = '#333';
    ctx.font = '14px -apple-system, sans-serif';
    ctx.fillText('价值函数', canvas.width / 2, padding + drawHeight / 2 + 20);
    
    if (valueFunc) {
        const maxValue = Math.max(...valueFunc);
        const minValue = Math.min(...valueFunc);
        const valueRange = maxValue - minValue || 1;
        
        ctx.strokeStyle = '#667eea';
        ctx.lineWidth = 2;
        ctx.beginPath();
        
        valueFunc.forEach((val, i) => {
            const screenX = padding + i * xScale;
            const screenY = valueY + 50 - ((val - minValue) / valueRange) * 100;
            
            if (i === 0) {
                ctx.moveTo(screenX, screenY);
            } else {
                ctx.lineTo(screenX, screenY);
            }
        });
        ctx.stroke();
        
        valueFunc.forEach((val, i) => {
            const screenX = padding + i * xScale;
            const screenY = valueY + 50 - ((val - minValue) / valueRange) * 100;
            
            ctx.fillStyle = '#667eea';
            ctx.beginPath();
            ctx.arc(screenX, screenY, 3, 0, Math.PI * 2);
            ctx.fill();
        });
    }
    
    ctx.strokeStyle = '#999';
    ctx.lineWidth = 1;
    for (let i = 0; i < x.length; i += Math.ceil(x.length / 10)) {
        const screenX = padding + i * xScale;
        
        ctx.beginPath();
        ctx.moveTo(screenX, centerY + 70);
        ctx.lineTo(screenX, centerY + 80);
        ctx.stroke();
        
        ctx.fillStyle = '#666';
        ctx.font = '10px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.fillText(x[i].toFixed(1), screenX, centerY + 95);
    }
}

function draw2DPolicy(ctx, canvas, padding, drawWidth, drawHeight, policyData) {
    const X = policyData.X;
    const Y = policyData.Y;
    const policy = policyData.policy;
    
    const gridSize = X.length;
    const cellWidth = drawWidth / gridSize;
    const cellHeight = drawHeight / gridSize;
    
    const colors = ['#ff6b6b', '#4ecdc4', '#96ceb4', '#45b7d1'];
    const arrows = ['←', '→', '↓', '↑'];
    
    for (let i = 0; i < gridSize; i++) {
        for (let j = 0; j < gridSize; j++) {
            const action = policy[i][j];
            const x = padding + j * cellWidth;
            const y = padding + i * cellHeight;
            
            ctx.fillStyle = colors[action];
            ctx.globalAlpha = 0.7;
            ctx.fillRect(x, y, cellWidth, cellHeight);
            ctx.globalAlpha = 1;
            
            ctx.strokeStyle = 'rgba(255,255,255,0.3)';
            ctx.lineWidth = 0.5;
            ctx.strokeRect(x, y, cellWidth, cellHeight);
            
            if (gridSize <= 20) {
                ctx.fillStyle = '#fff';
                ctx.font = 'bold 12px -apple-system, sans-serif';
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                ctx.fillText(arrows[action], x + cellWidth / 2, y + cellHeight / 2);
            }
        }
    }
    
    if (policyData.goal) {
        const goal = policyData.goal;
        const bounds = policyData.bounds;
        const goalX = padding + ((goal[0] - bounds[0]) / (bounds[1] - bounds[0])) * drawWidth;
        const goalY = padding + ((goal[1] - bounds[0]) / (bounds[1] - bounds[0])) * drawHeight;
        
        ctx.fillStyle = '#ffcc00';
        ctx.beginPath();
        ctx.arc(goalX, goalY, 15, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 3;
        ctx.stroke();
        
        ctx.fillStyle = '#333';
        ctx.font = 'bold 14px -apple-system, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('G', goalX, goalY);
    }
    
    if (policyData.start) {
        const start = policyData.start;
        const bounds = policyData.bounds;
        const startX = padding + ((start[0] - bounds[0]) / (bounds[1] - bounds[0])) * drawWidth;
        const startY = padding + ((start[1] - bounds[0]) / (bounds[1] - bounds[0])) * drawHeight;
        
        ctx.fillStyle = '#28a745';
        ctx.beginPath();
        ctx.arc(startX, startY, 12, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.stroke();
        
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 12px -apple-system, sans-serif';
        ctx.fillText('S', startX, startY);
    }
    
    ctx.fillStyle = '#333';
    ctx.font = '12px -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('X', canvas.width - padding, canvas.height - padding / 2);
    ctx.save();
    ctx.translate(padding / 2, padding);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Y', 0, 0);
    ctx.restore();
}

async function runComparison() {
    const policyType = document.getElementById('comparisonPolicy').value;
    const numSamples = parseInt(document.getElementById('comparisonSamples').value);
    
    try {
        showStatus(`正在对比 ${policyType.toUpperCase()} 与 DP 策略...`, 'info');
        
        const response = await fetch(`${API_BASE}/compare`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                policy_type: policyType,
                num_samples: numSamples,
            }),
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({ error: `HTTP error: ${response.status}` }));
            let errorMsg = errorData.error || `请求失败 (状态码: ${response.status})`;
            
            if (response.status === 400) {
                if (errorMsg.includes('DP solver')) {
                    errorMsg = '请先训练 DP 模型！点击"训练 DP"按钮。';
                } else if (errorMsg.includes('DQN') || errorMsg.includes('A2C')) {
                    errorMsg = `请先训练 ${policyType.toUpperCase()} 模型！点击"训练 ${policyType.toUpperCase()}"按钮。`;
                }
            }
            
            showStatus(errorMsg, 'error');
            
            document.getElementById('agreementRate').textContent = '-';
            document.getElementById('sampleCount').textContent = '-';
            document.getElementById('differenceCount').textContent = '-';
            
            const canvas = document.getElementById('comparisonCanvas');
            const ctx = canvas.getContext('2d');
            drawEmptyCanvas(ctx, canvas, '请先训练 DP 和 ' + policyType.toUpperCase() + ' 模型');
            return;
        }
        
        const result = await response.json();
        
        if (result.error) {
            showStatus(result.error, 'error');
            return;
        }
        
        if (!result.states || result.states.length === 0) {
            showStatus('没有有效的状态样本可对比', 'error');
            return;
        }
        
        document.getElementById('agreementRate').textContent = (result.agreement_rate * 100).toFixed(1) + '%';
        document.getElementById('sampleCount').textContent = result.num_samples;
        document.getElementById('differenceCount').textContent = result.differences.reduce((a, b) => a + b, 0);
        
        drawComparison(result);
        showStatus('对比完成!', 'success');
    } catch (error) {
        showStatus(`对比失败: ${error.message}`, 'error');
        console.error('Comparison error:', error);
    }
}

function drawComparison(comparisonData) {
    const canvas = document.getElementById('comparisonCanvas');
    const ctx = canvas.getContext('2d');
    
    ctx.fillStyle = '#f8f9fa';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    const padding = 50;
    const drawWidth = canvas.width - 2 * padding;
    const drawHeight = canvas.height - 2 * padding;
    
    const states = comparisonData.states;
    const dpActions = comparisonData.dp_actions;
    const otherActions = comparisonData.other_actions;
    const differences = comparisonData.differences;
    
    const dim = states[0].length;
    const bounds = [-10, 10];
    
    if (dim === 1) {
        const xScale = drawWidth / (bounds[1] - bounds[0]);
        const centerY = padding + drawHeight / 2;
        
        ctx.strokeStyle = '#ccc';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(padding, centerY);
        ctx.lineTo(canvas.width - padding, centerY);
        ctx.stroke();
        
        states.forEach((state, i) => {
            const x = padding + (state[0] - bounds[0]) * xScale;
            const isDifferent = differences[i];
            
            ctx.fillStyle = isDifferent ? '#ff6b6b' : '#28a745';
            ctx.beginPath();
            ctx.arc(x, centerY, 8, 0, Math.PI * 2);
            ctx.fill();
            
            if (isDifferent) {
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 2;
                ctx.stroke();
            }
        });
        
        ctx.font = '12px -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillStyle = '#28a745';
        ctx.fillText('● 一致', padding, canvas.height - 20);
        ctx.fillStyle = '#ff6b6b';
        ctx.fillText('● 差异', padding + 80, canvas.height - 20);
        
    } else {
        const xScale = drawWidth / (bounds[1] - bounds[0]);
        const yScale = drawHeight / (bounds[1] - bounds[0]);
        
        states.forEach((state, i) => {
            const x = padding + (state[0] - bounds[0]) * xScale;
            const y = padding + (state[1] - bounds[0]) * yScale;
            const isDifferent = differences[i];
            
            ctx.fillStyle = isDifferent ? '#ff6b6b' : '#28a745';
            ctx.beginPath();
            ctx.arc(x, y, 6, 0, Math.PI * 2);
            ctx.fill();
            
            if (isDifferent) {
                ctx.strokeStyle = '#fff';
                ctx.lineWidth = 1.5;
                ctx.stroke();
            }
        });
        
        ctx.font = '12px -apple-system, sans-serif';
        ctx.textAlign = 'left';
        ctx.fillStyle = '#28a745';
        ctx.fillText('● 一致', padding, canvas.height - 20);
        ctx.fillStyle = '#ff6b6b';
        ctx.fillText('● 差异', padding + 80, canvas.height - 20);
        ctx.fillStyle = '#333';
        ctx.fillText(`一致率: ${(comparisonData.agreement_rate * 100).toFixed(1)}%`, padding + 160, canvas.height - 20);
    }
    
    ctx.fillStyle = '#333';
    ctx.font = 'bold 14px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('策略差异分布图', canvas.width / 2, padding / 2);
}

function showStatus(message, type = 'info') {
    const statusEl = document.getElementById('trainingStatus');
    
    const colors = {
        'info': '#667eea',
        'success': '#28a745',
        'error': '#ff6b6b',
    };
    
    statusEl.style.color = colors[type];
    statusEl.textContent = message;
    
    if (type !== 'info') {
        setTimeout(() => {
            if (statusEl.textContent === message) {
                statusEl.textContent = '';
            }
        }, 5000);
    }
}
