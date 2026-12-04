'use strict';

const $ = id => document.getElementById(id);
const els = {
  mode: $('executionMode'), cameraInput: $('cameraInputToggle'), newGame: $('newGameBtn'), startFromCamera: $('startFromCameraBtn'), arm: $('armBtn'), board: $('xiangqiBoard'),
  humanSide: $('humanSideSelect'), firstTurn: $('firstTurnSelect'), difficulty: $('difficultySelect'),
  humanLegend: $('humanLegend'), robotLegend: $('robotLegend'),
  pieces: $('pieceLayer'), hits: $('hitLayer'), turn: $('turnChip'), hint: $('boardHint'),
  revision: $('revisionValue'), moveCount: $('moveCount'), visionSeq: $('visionSequence'), positionSource: $('positionSource'),
  robotStatus: $('robotStatus'), robotTask: $('robotTask'), robotPhase: $('robotPhase'), robotMove: $('robotMove'),
  robotOverlay: $('robotTaskOverlay'), robotProgress: $('robotProgressBar'),
  serverStatus: $('serverStatus'), cameraConnection: $('cameraConnection'), robotConnection: $('robotConnection'),
  dashboardConnection: $('dashboardConnection'), cameraLight: $('cameraLight'), robotLight: $('robotLight'),
  visionStatus: $('visionStatus'), visionTime: $('visionTime'), visionMiniBoard: $('visionMiniBoard'), log: $('eventLog'), clearLog: $('clearLogBtn'),
  history: $('historyList'), historyCount: $('historyCount'), toast: $('toast')
};

let socket = null;
let state = null;
let selected = null;
let lastVisionTime = null;
let cameraConnected = false;
let latestVisionKnownCells = 0;
let robotAnimationToken = 0;
let toastTimer = null;
let lastRobotReadinessSignature = null;

function send(payload) {
  if (!socket || socket.readyState !== WebSocket.OPEN) { toast('Chưa kết nối WebSocket server.'); return false; }
  socket.send(JSON.stringify(payload));
  return true;
}
function addLog(message, level = 'info') {
  const empty = els.log.querySelector('.log-empty');
  if (empty) empty.remove();
  const row = document.createElement('div');
  row.className = `log-entry ${level}`;
  const time = document.createElement('time');
  time.textContent = new Date().toLocaleTimeString('vi-VN');
  const text = document.createElement('span');
  text.textContent = message;
  row.append(time, text);
  els.log.prepend(row);
  while (els.log.children.length > 80) els.log.lastElementChild.remove();
}
function toast(message) {
  els.toast.textContent = message;
  els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 3200);
}
function pieceGlyph(code) {
  const glyphs = { r_k:'帥',r_a:'仕',r_b:'相',r_n:'馬',r_r:'車',r_c:'砲',r_p:'兵',b_k:'將',b_a:'士',b_b:'象',b_n:'馬',b_r:'車',b_c:'砲',b_p:'卒' };
  return glyphs[code] || '?';
}
function sideName(side) { return side === 'r' || side === 'RED' ? 'Đỏ' : 'Đen'; }
function sideDotClass(side) { return side === 'r' ? 'red' : 'black'; }
function position(r, c) {
  const x = 26 + c * 51;
  const y = 26 + r * (456 / 9);
  return { left: `${(x / 460) * 100}%`, top: `${(y / 510) * 100}%` };
}
function updateStartFromCameraButton() {
  if (!els.startFromCamera) return;
  const busy = state && ['ROBOT_MOVING', 'VERIFYING'].includes(state.gameStatus);
  const ready = cameraConnected && latestVisionKnownCells === 90 && !busy;
  els.startFromCamera.disabled = !ready;
  els.startFromCamera.textContent = !cameraConnected
    ? 'Chờ camera…'
    : latestVisionKnownCells < 90
      ? `Camera ${latestVisionKnownCells}/90 ô`
      : 'Bắt đầu từ camera';
  els.startFromCamera.title = ready
    ? 'Lấy đúng thế cờ hiện tại từ camera làm vị trí khởi tạo ván đấu'
    : 'Cần camera online, snapshot ổn định đủ 90/90 ô và robot không chạy task';
}

function renderBoard() {
  if (!state) return;
  els.pieces.innerHTML = '';
  els.hits.innerHTML = '';
  for (let r = 0; r < 10; r++) for (let c = 0; c < 9; c++) {
    const pos = position(r, c);
    const code = state.board[r][c];
    if (code) {
      const piece = document.createElement('div');
      piece.className = `piece ${code[0] === 'r' ? 'red' : 'black'}${selected && selected.r === r && selected.c === c ? ' selected' : ''}`;
      piece.style.left = pos.left; piece.style.top = pos.top;
      piece.textContent = pieceGlyph(code);
      piece.title = code;
      els.pieces.appendChild(piece);
    }
    const hit = document.createElement('button');
    hit.type = 'button'; hit.className = 'hit-cell';
    hit.style.left = pos.left; hit.style.top = pos.top;
    hit.setAttribute('aria-label', `Hàng ${r}, cột ${c}`);
    if (state.lastMove && ((state.lastMove.from.r === r && state.lastMove.from.c === c) || (state.lastMove.to.r === r && state.lastMove.to.c === c))) hit.classList.add('last');
    hit.addEventListener('click', () => onBoardCell(r, c));
    els.hits.appendChild(hit);
  }
  const humanSide = state.humanSide || 'r';
  const robotSide = state.robotSide || (humanSide === 'r' ? 'b' : 'r');
  const isHumanTurn = state.currentTurn === humanSide && state.gameStatus === 'HUMAN_TURN';
  els.humanLegend.innerHTML = `<i class="dot ${sideDotClass(humanSide)}"></i> Người chơi – ${sideName(humanSide)}`;
  els.robotLegend.innerHTML = `<i class="dot ${sideDotClass(robotSide)}"></i> Robot – ${sideName(robotSide)}`;
  els.turn.textContent = state.gameStatus === 'ROBOT_MOVING' ? `Robot (${sideName(robotSide)}) đang đi`
    : state.gameStatus === 'VERIFYING' ? 'Đang xác minh'
    : state.gameStatus === 'SYNCING_BOARD' ? 'Chờ đồng bộ bàn thật'
    : state.gameStatus === 'ROBOT_THINKING' ? `AI (${sideName(robotSide)}) đang tính`
    : state.gameStatus === 'WAITING_FOR_HARDWARE_ARM' ? 'Chờ ARM robot'
    : state.gameStatus === 'WAITING_FOR_PICK_PLACE_CAPABILITY' ? 'Chờ nghiệm thu gắp đặt'
    : state.gameStatus === 'WAITING_FOR_CAMERA' ? 'Chờ camera'
    : state.gameStatus === 'FINISHED' ? `Kết thúc – ${sideName(state.winner)} thắng`
    : state.gameStatus === 'ERROR' ? 'Có lỗi'
    : `${sideName(state.currentTurn)} đi`;
  if (state.executionMode === 'simulation') {
    if (state.gameStatus === 'SYNCING_BOARD') {
      els.hint.textContent = 'Camera đang đồng bộ bàn thật theo trạng thái mô phỏng. Hãy làm cho hai bàn trùng nhau.';
    } else if (state.cameraInputEnabled && cameraConnected) {
      els.hint.textContent = isHumanTurn ? `Camera input: di chuyển quân ${sideName(humanSide)} trên bàn thật; dashboard tự cập nhật.` : `Đang chờ robot ảo (${sideName(robotSide)}) hoàn thành.`;
    } else if (state.cameraInputEnabled && !cameraConnected) {
      els.hint.textContent = 'Camera input đang bật nhưng camera chưa kết nối. Kết nối app.py hoặc tắt Camera input để chơi trên dashboard.';
    } else {
      els.hint.textContent = isHumanTurn ? `Simulation: chọn quân ${sideName(humanSide)} rồi chọn ô đích trên dashboard.` : `Đang chờ robot ảo (${sideName(robotSide)}) hoàn thành.`;
    }
  } else {
    els.hint.textContent = isHumanTurn
      ? `Hardware: bạn di chuyển quân ${sideName(humanSide)}; robot được phân công phe ${sideName(robotSide)}.`
      : state.gameStatus === 'WAITING_FOR_PICK_PLACE_CAPABILITY'
        ? `Đến lượt ${sideName(robotSide)} nhưng chu trình gắp đặt chưa đủ điều kiện nghiệm thu.`
        : `Xem task tại Workbench :7860; chỉ chạy sau xác nhận cục bộ và kiểm tra tuyến.`;
  }
  els.revision.textContent = state.revision;
  els.positionSource.textContent = state.positionSource === 'CAMERA' ? 'Camera hiện tại' : 'Thế chuẩn';
  els.moveCount.textContent = state.totalMoves ?? state.moveHistory.length;
  els.historyCount.textContent = state.totalMoves ?? state.moveHistory.length;
  els.mode.value = state.executionMode;
  els.cameraInput.checked = !!state.cameraInputEnabled;
  els.cameraInput.disabled = state.executionMode !== 'simulation' || ['ROBOT_MOVING','ROBOT_THINKING','VERIFYING'].includes(state.gameStatus);
  els.cameraInput.parentElement.classList.toggle('is-disabled', els.cameraInput.disabled);
  els.arm.classList.toggle('hidden', state.executionMode !== 'hardware');
  els.arm.textContent = state.robotDisarmPending ? 'ĐANG DISARM…' : state.hardwareArmed ? 'DISARM ROBOT' : state.robotArmPending ? 'ĐANG ARM…' : 'ARM ROBOT';
  els.arm.disabled = state.robotArmPending || state.robotDisarmPending || state.gameStatus === 'ROBOT_MOVING' || state.gameStatus === 'VERIFYING' || (!state.hardwareArmed && !state.robotClientReady);
  els.arm.title = state.hardwareArmed ? 'Hủy ARM khi robot không chạy task' : state.robotClientReady ? 'Cấp quyền game có giám sát; mỗi task vẫn cần xác nhận cục bộ' : (state.robotHealth?.reasons || ['Robot RTDE chưa READY']).join(' · ');
  $('stopTaskBtn').classList.toggle('hidden', state.executionMode !== 'hardware' || !['ROBOT_MOVING','VERIFYING'].includes(state.gameStatus));
  $('recoverTaskBtn').classList.toggle('hidden', state.executionMode !== 'hardware' || state.gameStatus !== 'ERROR' || state.hardwareArmed || state.robotDisarmPending);
  els.arm.classList.toggle('btn-danger', !state.hardwareArmed);
  els.arm.classList.toggle('btn-secondary', state.hardwareArmed);
  renderHistory();
  updateStartFromCameraButton();
}
function onBoardCell(r, c) {
  const humanSide = state?.humanSide || 'r';
  if (!state || state.executionMode !== 'simulation' || state.gameStatus !== 'HUMAN_TURN' || state.currentTurn !== humanSide) return;
  if (state.cameraInputEnabled && cameraConnected) { toast('Camera input đang bật. Hãy di chuyển quân trên bàn thật, hoặc tắt Camera input để điều khiển tại đây.'); return; }
  const piece = state.board[r][c];
  if (!selected) {
    if (piece && piece[0] === humanSide) { selected = { r, c }; renderBoard(); }
    return;
  }
  if (piece && piece[0] === humanSide) { selected = { r, c }; renderBoard(); return; }
  const from = selected;
  selected = null;
  renderBoard();
  send({ type: 'DASHBOARD_MOVE_REQUEST', from, to: { r, c } });
}
function renderHistory() {
  const history = state.moveHistory || [];
  if (!history.length) { els.history.innerHTML = '<div class="log-empty">Ván đấu chưa bắt đầu.</div>'; return; }
  els.history.innerHTML = '';
  history.slice().reverse().forEach((item, idx) => {
    const row = document.createElement('div'); row.className = 'history-row';
    const num = document.createElement('span'); num.textContent = `#${(state.totalMoves ?? history.length) - idx}`;
    const who = document.createElement('span'); who.className = item.piece?.[0] === 'r' ? 'red-text' : 'black-text';
    who.textContent = `${item.by === 'ROBOT' ? 'Robot' : 'Người'} · ${pieceGlyph(item.piece)}`;
    const move = document.createElement('span'); move.textContent = `(${item.from.r},${item.from.c}) → (${item.to.r},${item.to.c})${item.captured ? ' ×' : ''}`;
    row.append(num, who, move); els.history.appendChild(row);
  });
}
function renderVisionBoard(board) {
  if (!Array.isArray(board) || board.length !== 10) return;
  els.visionMiniBoard.innerHTML = '';
  board.forEach(row => row.forEach(code => {
    const cell = document.createElement('div');
    cell.className = 'vision-cell';
    if (code === 'UNKNOWN') { cell.classList.add('unknown'); cell.textContent = '?'; }
    else if (code) { cell.classList.add(code[0] === 'r' ? 'red' : 'black'); cell.textContent = pieceGlyph(code); }
    else cell.textContent = '·';
    els.visionMiniBoard.appendChild(cell);
  }));
}
function updateRobotStatus(status, message) {
  els.robotStatus.textContent = String(status || 'UNKNOWN').replaceAll('_', ' ');
  els.robotStatus.className = 'status-pill ' + (/ERROR|FAIL/i.test(status) ? 'status-error' : /EXECUT|MOV|GRIP|LIFT|RELEAS|VERIFY/i.test(status) ? 'status-busy' : 'status-idle');
  if (message) els.robotOverlay.textContent = message;
}
function setArmPose(target) {
  // A 2-link planar schematic. It is a visual simulator, not a UR3e kinematic model.
  const base = { x: 240, y: 207 }, l1 = 92, l2 = 76;
  let end;
  if (!target) end = { x: 240, y: 56 };
  else {
    const x = target.c ?? 4, y = target.r ?? 4;
    end = { x: 240 + (x - 4) * 22, y: 115 + (y - 4.5) * 7 };
  }
  let dx = end.x - base.x, dy = end.y - base.y;
  let d = Math.max(Math.abs(l1 - l2) + 1, Math.min(l1 + l2 - 1, Math.hypot(dx, dy)));
  const angle = Math.atan2(dy, dx);
  const cosElbow = Math.max(-1, Math.min(1, (d*d - l1*l1 - l2*l2) / (2*l1*l2)));
  const elbowAngle = Math.acos(cosElbow);
  const shoulderAngle = angle - Math.atan2(l2 * Math.sin(elbowAngle), l1 + l2 * Math.cos(elbowAngle));
  const elbow = { x: base.x + l1 * Math.cos(shoulderAngle), y: base.y + l1 * Math.sin(shoulderAngle) };
  const wrist = { x: base.x + l1 * Math.cos(shoulderAngle) + l2 * Math.cos(shoulderAngle + elbowAngle), y: base.y + l1 * Math.sin(shoulderAngle) + l2 * Math.sin(shoulderAngle + elbowAngle) };
  $('armUpper').setAttribute('x2', elbow.x); $('armUpper').setAttribute('y2', elbow.y);
  $('armFore').setAttribute('x1', elbow.x); $('armFore').setAttribute('y1', elbow.y); $('armFore').setAttribute('x2', wrist.x); $('armFore').setAttribute('y2', wrist.y);
  $('armElbow').setAttribute('cx', elbow.x); $('armElbow').setAttribute('cy', elbow.y);
  $('armWrist').setAttribute('cx', wrist.x); $('armWrist').setAttribute('cy', wrist.y);
  $('armGripper').setAttribute('transform', `translate(${wrist.x} ${wrist.y})`);
  $('targetMarker').setAttribute('cx', end.x); $('targetMarker').setAttribute('cy', end.y); $('targetMarker').setAttribute('opacity', target ? '.85' : '0');
}
function animateArm(target) {
  const token = ++robotAnimationToken;
  const fromPose = {
    upperX: Number($('armUpper').getAttribute('x1')), upperY: Number($('armUpper').getAttribute('y1')),
    elbowX: Number($('armElbow').getAttribute('cx')), elbowY: Number($('armElbow').getAttribute('cy')),
    wristX: Number($('armWrist').getAttribute('cx')), wristY: Number($('armWrist').getAttribute('cy'))
  };
  // Move smoothly by interpolating a set of target poses; use target as a stable visual cue.
  setArmPose(target);
  const finalPose = {
    elbowX: Number($('armElbow').getAttribute('cx')), elbowY: Number($('armElbow').getAttribute('cy')),
    wristX: Number($('armWrist').getAttribute('cx')), wristY: Number($('armWrist').getAttribute('cy'))
  };
  const upper = $('armUpper'), fore = $('armFore'), elbow = $('armElbow'), wrist = $('armWrist'), grip = $('armGripper');
  const endAt = performance.now() + 520;
  function frame(now) {
    if (token !== robotAnimationToken) return;
    const t = Math.min(1, 1 - (endAt - now) / 520);
    const ease = t*t*(3-2*t);
    const ex = fromPose.elbowX + (finalPose.elbowX-fromPose.elbowX)*ease;
    const ey = fromPose.elbowY + (finalPose.elbowY-fromPose.elbowY)*ease;
    const wx = fromPose.wristX + (finalPose.wristX-fromPose.wristX)*ease;
    const wy = fromPose.wristY + (finalPose.wristY-fromPose.wristY)*ease;
    upper.setAttribute('x2', ex); upper.setAttribute('y2', ey);
    fore.setAttribute('x1', ex); fore.setAttribute('y1', ey); fore.setAttribute('x2', wx); fore.setAttribute('y2', wy);
    elbow.setAttribute('cx', ex); elbow.setAttribute('cy', ey); wrist.setAttribute('cx', wx); wrist.setAttribute('cy', wy);
    grip.setAttribute('transform', `translate(${wx} ${wy})`);
    if (t < 1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
function handleRobotTask(data) {
  els.robotTask.textContent = data.taskId || '—';
  els.robotMove.textContent = `(${data.from.r},${data.from.c}) → (${data.to.r},${data.to.c})`;
  els.robotProgress.style.width = '0%';
  const robotSide = data.robotSide || data.side || 'b';
  const capturedText = data.capturedPiece ? `; quân ${sideName(data.humanSide || (robotSide === 'r' ? 'b' : 'r'))} bị ăn: ${pieceGlyph(data.capturedPiece)}` : '';
  updateRobotStatus('EXECUTING', `Robot di chuyển quân ${sideName(robotSide)}: ${pieceGlyph(data.piece)}${capturedText}`);
  animateArm(data.from);
  addLog(`Robot (${sideName(robotSide)}) đi quân ${pieceGlyph(data.piece)} ${els.robotMove.textContent}${capturedText}`);
}
function handleRobotProgress(data) {
  els.robotPhase.textContent = data.phase || '—';
  els.robotProgress.style.width = `${data.progress || 0}%`;
  updateRobotStatus(data.phase || 'EXECUTING', data.message || 'Robot đang di chuyển');
  if (data.target) animateArm(data.target);
  else animateArm(null);
}
function handleMessage(data) {
  switch (data.type) {
    case 'WELCOME':
      state = data.state;
      latestVisionKnownCells = state.latestVisionKnownCells || 0;
      els.humanSide.value = state.humanSide || 'r';
      els.firstTurn.value = state.firstTurn || 'r';
      els.difficulty.value = state.difficulty || 'medium';
      els.serverStatus.textContent = 'CONNECTED'; els.serverStatus.className = 'status-pill status-online';
      updateRobotStatus(state.robotStatus, 'Simulator sẵn sàng'); renderBoard(); addLog('Đã kết nối tới game server'); break;
    case 'BOARD_STATE':
      state = data; selected = null; renderBoard();
      updateRobotStatus(data.robotStatus, data.gameStatus);
      if (data.lastError) addLog(`Game error: ${data.lastError}`, 'error');
      break;
    case 'CLIENT_STATUS':
      if (data.role === 'camera') {
        cameraConnected = !!data.online;
        if (!cameraConnected) latestVisionKnownCells = 0;
        els.cameraConnection.textContent = data.online ? 'Online' : 'Chưa kết nối';
        els.cameraLight.classList.toggle('online', !!data.online);
        updateStartFromCameraButton();
        if (state) renderBoard();
      }
      if (data.role === 'robot') { els.robotConnection.textContent = data.online ? 'Robot client online · kiểm tra RTDE' : (state?.executionMode === 'simulation' ? 'Simulator nội bộ' : 'Chưa kết nối'); els.robotLight.classList.toggle('online', !!data.online); }
      if (data.role === 'dashboard') els.dashboardConnection.textContent = data.online ? 'Online' : 'Offline';
      addLog(`${data.role} ${data.online ? 'connected' : 'disconnected'}`); break;
    case 'VISION_PREVIEW':
      latestVisionKnownCells = data.knownCells ?? 0;
      renderVisionBoard(data.board);
      updateStartFromCameraButton();
      els.visionStatus.textContent = `Snapshot ổn định · ${data.knownCells ?? 90}/90 ô rõ`;
      els.visionSeq.textContent = data.sequence ?? '—';
      els.visionTime.textContent = new Date(data.timestamp || Date.now()).toLocaleTimeString('vi-VN');
      els.cameraConnection.textContent = 'Online · snapshot received';
      addLog(`Camera snapshot #${data.sequence ?? '?'} · ${data.knownCells ?? 90}/90 ô rõ`, 'info'); break;
    case 'VISION_MOVE_REJECTED':
      addLog(`Vision move rejected: ${data.reason} – ${data.message}`, 'warn'); toast(data.message || 'Nước đi từ camera chưa được xác nhận.'); break;
    case 'SIMULATION_SYNC_REQUIRED':
      addLog(data.message || 'Cần đồng bộ bàn cờ vật lý với bàn mô phỏng.', 'warn'); toast(data.message || 'Hãy đồng bộ bàn cờ vật lý.'); break;
    case 'SIMULATION_BOARD_SYNCED':
      addLog(data.message || 'Bàn cờ đã đồng bộ.', 'info'); toast('Đồng bộ thành công. Đến lượt bạn.'); break;
    case 'SIMULATION_SYNC_PENDING':
      addLog(data.message || 'Bàn thật chưa khớp bàn mô phỏng.', 'warn'); break;
    case 'SIMULATION_CAMERA_DISCONNECTED':
      addLog(data.message, 'warn'); toast(data.message); break;
    case 'CAMERA_INPUT_CHANGED':
      addLog(`Camera input ${data.enabled ? 'enabled' : 'disabled'}`); break;
    case 'GAME_SETTINGS':
      els.humanSide.value = data.humanSide || 'r';
      els.firstTurn.value = data.firstTurn || 'r';
      els.difficulty.value = data.difficulty || 'medium';
      addLog(`Game settings: người chơi ${sideName(data.humanSide)}, đi trước ${sideName(data.firstTurn)}, độ khó ${data.difficulty}`);
      break;
    case 'GAME_STARTED_FROM_CAMERA':
      addLog(`Đã nhập thế cờ từ camera · snapshot #${data.sequence ?? '?'} · ${data.knownCells}/90 ô · ${data.legalMoveCount ?? 0} nước hợp lệ`, 'info');
      toast(data.message || 'Đã bắt đầu từ bàn cờ camera.');
      break;
    case 'SIMULATION_SYNC_SKIPPED':
      addLog(data.message, 'warn'); toast(data.message); break;
    case 'VISION_REJECTED': addLog(`Vision snapshot rejected: ${data.reason}`, 'warn'); break;
    case 'ROBOT_READY':
      if (state) { state.robotClientReady = data.ready === true && data.connected === true; state.robotHealth = data; renderBoard(); }
      const canPickPlace = data.capabilities?.pick_place === true;
      els.robotConnection.textContent = data.ready
        ? `${canPickPlace ? 'READY' : 'COMMISSIONING REQUIRED'} · ${data.robot_ip || 'UR3e'}`
        : `Kết nối nhưng chưa READY · ${(data.reasons || []).slice(0, 2).join('; ') || 'kiểm tra cấu hình'}`;
      els.robotConnection.title = data.ready && !canPickPlace
        ? 'Đã bỏ driver gripper. Robot chưa thể thực hiện Pick & Place.'
        : (data.reasons || []).join('; ');
      els.robotLight.classList.toggle('online', data.connected === true);
      const readinessSignature = JSON.stringify({
        ready: data.ready === true,
        connected: data.connected === true,
        robot_ip: data.robot_ip || null,
        reasons: (data.reasons || []).slice(0, 20)
      });
      if (readinessSignature !== lastRobotReadinessSignature) {
        lastRobotReadinessSignature = readinessSignature;
        addLog(data.ready ? `UR3e READY tại ${data.robot_ip}` : `UR3e chưa READY: ${(data.reasons || []).join('; ')}`, data.ready ? 'info' : 'warn');
      }
      break;
    case 'HARDWARE_ARMING': updateRobotStatus('ARMING', data.message); toast('Đang yêu cầu ARM UR3e…'); addLog(data.message || 'UR3e ARM request'); break;
    case 'HARDWARE_DISARMING': updateRobotStatus('DISARMING', data.message); toast('Đang yêu cầu DISARM UR3e…'); addLog(data.message || 'UR3e DISARM request'); break;
    case 'HARDWARE_ARM_FAILED': updateRobotStatus('ARM_FAILED', data.message); toast(`ARM thất bại: ${data.message}`); addLog(`ARM failed: ${data.message}`, 'error'); break;
    case 'HARDWARE_DISARM_FAILED': updateRobotStatus('DISARM_FAILED', data.message); toast(`DISARM thất bại: ${data.message}`); addLog(`DISARM failed: ${data.message}`, 'error'); break;
    case 'HUMAN_MOVE_ACCEPTED':
      addLog(`Đã đồng bộ nước đi ${sideName(data.side)} · revision ${data.revision}. Robot đang chờ Pick & Place.`, 'info');
      break;
    case 'ROBOT_TASK_STARTED': handleRobotTask(data); break;
    case 'ROBOT_TASK_BLOCKED':
      updateRobotStatus('MOTION_ONLY', data.message || 'Pick & Place chưa được bật');
      addLog(data.message || 'Robot task bị chặn vì chưa có Pick & Place', 'warn');
      toast(data.message || 'Robot hiện chỉ ở chế độ chưa nghiệm thu');
      break;
    case 'ROBOT_STATUS': handleRobotProgress(data); break;
    case 'ROBOT_EXECUTION_DONE':
      els.robotProgress.style.width = '100%'; updateRobotStatus('VERIFYING', data.simulated ? 'Robot ảo đã hoàn thành' : 'Chờ camera xác minh bàn cờ');
      animateArm(null); addLog(`Robot task ${data.taskId} done`); break;
    case 'ROBOT_BOARD_VERIFIED': addLog(`Camera xác nhận robot task ${data.taskId}`, 'info'); break;
    case 'ROBOT_MOVE_COMMITTED': addLog('Nước đi của robot đã được commit', 'info'); break;
    case 'ROBOT_EXECUTION_FAILED': updateRobotStatus('ERROR', data.reason); addLog(`Robot failed: ${data.reason}`, 'error'); toast(`Robot lỗi: ${data.reason}`); break;
    case 'EXECUTION_MODE_CHANGED': toast(`Đã chuyển sang ${data.executionMode.toUpperCase()}`); addLog(`Mode changed: ${data.executionMode}`); break;
    case 'HARDWARE_ARMED':
      if (state) { state.hardwareArmed = !!data.hardwareArmed; state.robotArmPending = false; renderBoard(); }
      toast(data.hardwareArmed ? (data.capabilities?.pick_place ? 'UR3e đã ARM' : 'UR3e đã ARM ở chế độ chưa nghiệm thu') : 'Hardware đã DISARM');
      addLog(data.hardwareArmed ? (data.capabilities?.pick_place ? 'UR3e hardware ARMED' : 'UR3e ARMED · COMMISSIONING REQUIRED · Pick & Place disabled') : 'UR3e hardware DISARMED', data.hardwareArmed ? 'warn' : 'info');
      break;
    case 'COMMAND_REJECTED': if (state) els.mode.value = state.executionMode; toast(data.message); addLog(`Command rejected: ${data.message}`, 'warn'); break;
    case 'GAME_OVER': toast(`${sideName(data.winner)} thắng`); addLog(`Game over: ${sideName(data.winner)} wins`); break;
    default: if (data.type) addLog(`Event: ${data.type}`);
  }
}
function connect() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  socket = new WebSocket(`${proto}//${location.host}/ws`);
  socket.addEventListener('open', () => { socket.send(JSON.stringify({ type: 'HELLO', role: 'dashboard' })); });
  socket.addEventListener('message', event => {
    try { handleMessage(JSON.parse(event.data)); } catch (error) { addLog(`Message parse error: ${error.message}`, 'error'); }
  });
  socket.addEventListener('close', () => {
    els.serverStatus.textContent = 'DISCONNECTED'; els.serverStatus.className = 'status-pill status-error';
    toast('Mất kết nối server. Đang thử kết nối lại…'); setTimeout(connect, 1800);
  });
  socket.addEventListener('error', () => addLog('WebSocket connection error', 'error'));
}

els.mode.addEventListener('change', () => send({ type: 'SET_EXECUTION_MODE', mode: els.mode.value }));
els.cameraInput.addEventListener('change', () => send({ type: 'SET_CAMERA_INPUT', enabled: els.cameraInput.checked }));
els.newGame.addEventListener('click', () => {
  if (state?.executionMode === 'hardware' && !confirm('Reset chỉ reset trạng thái phần mềm. Hãy bảo đảm bàn cờ vật lý đang ở vị trí ban đầu. Tiếp tục?')) return;
  send({
    type: 'RESET_GAME',
    humanSide: els.humanSide.value,
    firstTurn: els.firstTurn.value,
    difficulty: els.difficulty.value
  });
});
els.startFromCamera.addEventListener('click', () => {
  if (state?.totalMoves > 0 && !confirm('Bắt đầu ván mới từ thế cờ hiện tại trên camera? Lịch sử nước đi trước đó sẽ được xóa.')) return;
  send({
    type: 'START_FROM_CAMERA',
    humanSide: els.humanSide.value,
    firstTurn: els.firstTurn.value,
    difficulty: els.difficulty.value
  });
});
els.arm.addEventListener('click', () => {
  if (state?.hardwareArmed) send({ type: 'DISARM_HARDWARE' });
  else if (confirm('Xác nhận khu vực robot đã được kiểm tra an toàn, không có người/vật cản trong vùng làm việc và nút dừng khẩn cấp hoạt động?')) send({ type: 'ARM_HARDWARE', confirmed: true });
});
$('stopTaskBtn').addEventListener('click', () => send({type:'STOP_GAME_TASK'}));
$('recoverTaskBtn').addEventListener('click', () => { if (confirm('Đã kiểm tra robot đứng yên, tay gắp an toàn, DISARM và khôi phục bàn đúng trước task lỗi?')) send({type:'RECOVER_GAME',confirmed:true}); });
els.clearLog.addEventListener('click', () => { els.log.innerHTML = '<div class="log-empty">Log đã được xóa.</div>'; });

setArmPose(null);
connect();
