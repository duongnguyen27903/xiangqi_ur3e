'use strict';

const express = require('express');
const http = require('http');
const WebSocket = require('ws');
const path = require('path');
require('dotenv').config({ path: path.resolve(__dirname, '..', '.env') });
const { GameManager } = require('./game_manager');
const Xiangqi = require('../public/js/xiangqi.js');

const app = express();
const PORT = Number(process.env.PORT || 3000);
const HOST = process.env.HOST || '127.0.0.1';
if (!['127.0.0.1','localhost','::1'].includes(HOST)) throw new Error('Hardware game server must bind to loopback.');
app.use(express.json({ limit: '1mb' }));
app.use(express.static(path.join(__dirname, '..', 'public')));

const server = http.createServer(app);
const wss = new WebSocket.Server({ server, path: '/ws', maxPayload: 2 * 1024 * 1024 });
const clients = new Set();
const roleClients = { dashboard: new Set(), camera: new Set(), robot: new Set() };

function send(ws, payload) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}
function broadcast(payload) {
  const encoded = JSON.stringify(payload);
  for (const ws of clients) if (ws.readyState === WebSocket.OPEN) ws.send(encoded);
}
function sendToRole(role, payload) {
  for (const ws of roleClients[role] || []) send(ws, payload);
}
function getRobotClient() {
  for (const ws of roleClients.robot) if (ws.readyState === WebSocket.OPEN) return ws;
  return null;
}
function getCameraClient() {
  for (const ws of roleClients.camera) if (ws.readyState === WebSocket.OPEN) return ws;
  return null;
}

const game = new GameManager({ broadcast, sendToRole, getRobotClient, getCameraClient });

app.get('/api/health', (_req, res) => res.json({ ok: true, service: 'xiangqi-ur3e-server', clients: clients.size }));
app.get('/api/state', (_req, res) => res.json(game.snapshot()));

function removeClient(ws) {
  clients.delete(ws);
  if (ws.role && roleClients[ws.role]) roleClients[ws.role].delete(ws);
  if (ws.role === 'robot' || ws.role === 'camera') {
    game.handleHardwareClientDisconnect(ws.role);
    broadcast({ type: 'CLIENT_STATUS', role: ws.role, online: false });
  } else if (ws.role) {
    broadcast({ type: 'CLIENT_STATUS', role: ws.role, online: roleClients[ws.role].size > 0 });
  }
}

function validRole(role) { return ['dashboard', 'camera', 'robot'].includes(role); }
function parseBoard(data) {
  if (!Xiangqi.isValidObservedBoard(data.board)) throw new Error('board phải là ma trận 10x9; ô chưa rõ dùng UNKNOWN, ô trống dùng null');
  if (Xiangqi.knownCellCount(data.board) < 72) throw new Error('Snapshot có ít hơn 72/90 ô được nhận diện rõ');
  return data.board;
}

wss.on('connection', (ws, req) => {
  const origin = req.headers.origin;
  if (origin) {
    try { const u = new URL(origin); if (!['127.0.0.1','localhost','[::1]'].includes(u.hostname) || Number(u.port || 80) !== PORT) throw new Error('origin'); }
    catch (_) { ws.close(1008, 'Local dashboard origin required'); return; }
  }
  clients.add(ws);
  ws.role = null;
  ws.isAlive = true;
  ws.on('pong', () => { ws.isAlive = true; });
  console.log(`[WS] client connected from ${req.socket.remoteAddress || 'unknown'}`);

  ws.on('message', raw => {
    let data;
    try { data = JSON.parse(raw.toString()); }
    catch (_error) { send(ws, { type: 'ERROR', message: 'Invalid JSON' }); return; }

    try {
      if (data.type === 'HELLO') {
        if (!validRole(data.role)) throw new Error('role phải là dashboard, camera hoặc robot');
        if ((data.role === 'robot' || data.role === 'camera') && [...roleClients[data.role]].some(client => client !== ws && client.readyState === WebSocket.OPEN)) {
          throw new Error(`Đã có một ${data.role.toUpperCase()}_CLIENT kết nối; chỉ cho phép một client loại này.`);
        }
        if (ws.role) throw new Error('Không được thay đổi role trên cùng kết nối.');
        ws.role = data.role;
        roleClients[ws.role].add(ws);
        send(ws, { type: 'WELCOME', role: ws.role, state: game.snapshot() });
        // Tell a newly connected dashboard which clients were already online.
        for (const role of Object.keys(roleClients)) {
          send(ws, { type: 'CLIENT_STATUS', role, online: roleClients[role].size > 0, count: roleClients[role].size });
        }
        broadcast({ type: 'CLIENT_STATUS', role: ws.role, online: true, count: roleClients[ws.role].size });
        console.log(`[WS] registered role=${ws.role}`);
        return;
      }
      if (!ws.role) throw new Error('Gửi HELLO trước khi gửi dữ liệu');

      switch (data.type) {
        case 'BOARD_SNAPSHOT': {
          if (ws.role !== 'camera') throw new Error('Chỉ CAMERA_CLIENT được gửi BOARD_SNAPSHOT');
          if (data.stable !== true) return;
          const board = parseBoard(data);
          game.handleVisionSnapshot(board, { sequence: data.sequence, timestamp: data.timestamp, stable: true, hardwareVerified: data.hardwareVerified === true, yoloVerified: data.yoloVerified === true });
          break;
        }
        case 'DASHBOARD_MOVE_REQUEST': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được gửi nước đi');
          game.handleDashboardMove(data.from, data.to);
          break;
        }
        case 'SET_EXECUTION_MODE': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được đổi chế độ');
          game.setExecutionMode(data.mode);
          break;
        }
        case 'SET_CAMERA_INPUT': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được bật/tắt camera input');
          game.setCameraInputEnabled(data.enabled === true);
          break;
        }
        case 'ARM_HARDWARE': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được arm hardware');
          game.armHardware(data.confirmed === true);
          break;
        }
        case 'DISARM_HARDWARE': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được disarm hardware');
          game.disarmHardware();
          break;
        }
        case 'RESET_GAME': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được reset');
          game.reset({
            humanSide: data.humanSide,
            firstTurn: data.firstTurn,
            difficulty: data.difficulty
          });
          break;
        }
        case 'START_FROM_CAMERA': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được bắt đầu ván từ camera');
          game.startFromCamera({
            humanSide: data.humanSide,
            firstTurn: data.firstTurn,
            difficulty: data.difficulty
          });
          break;
        }
        case 'RECOVER_GAME': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được recovery');
          game.recoverToHumanTurn(data.confirmed === true);
          break;
        }
        case 'STOP_GAME_TASK': {
          if (ws.role !== 'dashboard') throw new Error('Chỉ dashboard được yêu cầu dừng task');
          game.stopGameTask();
          break;
        }
        case 'ROBOT_READY': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_READY');
          game.handleRobotReady(data);
          break;
        }
        case 'ROBOT_ARMED': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_ARMED');
          game.handleRobotArmed(data);
          break;
        }
        case 'ROBOT_ARM_FAILED': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_ARM_FAILED');
          game.handleRobotArmFailed(data);
          break;
        }
        case 'ROBOT_DISARMED': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_DISARMED');
          game.handleRobotDisarmed(data);
          break;
        }
        case 'ROBOT_DISARM_FAILED': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_DISARM_FAILED');
          game.handleRobotDisarmFailed(data);
          break;
        }
        case 'ROBOT_STATUS': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_STATUS');
          game.handleRobotStatus(data);
          break;
        }
        case 'ROBOT_EXECUTION_DONE': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_EXECUTION_DONE');
          game.handleRobotDone(data);
          break;
        }
        case 'ROBOT_EXECUTION_FAILED': {
          if (ws.role !== 'robot') throw new Error('Chỉ robot client được gửi ROBOT_EXECUTION_FAILED');
          game.handleRobotDone({ ...data, status: 'FAILED' });
          break;
        }
        case 'PING': send(ws, { type: 'PONG', timestamp: Date.now() }); break;
        default: throw new Error(`Event không được hỗ trợ: ${String(data.type)}`);
      }
    } catch (error) {
      send(ws, { type: 'COMMAND_REJECTED', command: data.type || 'UNKNOWN', message: error.message });
      console.warn(`[WS] rejected ${data.type}: ${error.message}`);
    }
  });

  ws.on('close', () => { removeClient(ws); console.log(`[WS] client disconnected role=${ws.role || 'unregistered'}`); });
  ws.on('error', error => console.error('[WS] client error:', error.message));
});

const watchdog = setInterval(() => game.tick(), 1000);
const heartbeat = setInterval(() => {
  for (const ws of clients) {
    if (ws.isAlive === false) { ws.terminate(); continue; }
    ws.isAlive = false;
    ws.ping();
  }
}, 30000);

server.listen(PORT, HOST, () => {
  console.log(`Xiangqi UR3e server: http://localhost:${PORT} (bind ${HOST})`);
  console.log(`WebSocket endpoint: ws://localhost:${PORT}/ws`);
  console.log(`Default execution mode: ${game.executionMode.toUpperCase()} (no motion on startup; supervised tasks only)`);
});

function shutdown() {
  clearInterval(heartbeat); clearInterval(watchdog);
  for (const ws of clients) ws.close(1001, 'Server shutting down');
  server.close(() => process.exit(0));
}
process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
