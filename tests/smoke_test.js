'use strict';
const assert = require('node:assert/strict');
process.env.ROBOT_SIM_STEP_MS = '1';
const X = require('../public/js/xiangqi.js');
const { GameManager } = require('../server/game_manager.js');

async function waitFor(predicate, timeoutMs = 2000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (predicate()) return;
    await new Promise(resolve => setTimeout(resolve, 10));
  }
  throw new Error('Timed out waiting for expected state');
}
function manager(extra = {}) {
  const events = [];
  const game = new GameManager({
    broadcast: event => events.push(event),
    sendToRole: () => {},
    getRobotClient: () => null,
    getCameraClient: () => null,
    ...extra
  });
  return { game, events };
}

(async () => {
  const initial = X.cloneBoard(X.INITIAL_BOARD);
  assert.equal(X.isValidBoard(initial), true);
  assert.equal(X.allLegalMoves(initial, X.RED).length, 44);
  assert.equal(X.allLegalMoves(initial, X.BLACK).length, 44);

  // Default roles: human plays Red first; the robot is always the opposite side.
  const { game: defaultSidesGame } = manager();
  assert.equal(defaultSidesGame.humanSide, X.RED);
  assert.equal(defaultSidesGame.robotSide, X.BLACK);
  assert.equal(defaultSidesGame.firstTurn, X.RED);

  // Camera-imported mid-game positions: two ordinary plies from the initial
  // setup produce a valid non-opening board with Red to move.
  const midGameBoard1 = X.applyMove(initial, { r: 6, c: 0 }, { r: 5, c: 0 });
  const midGameBoard = X.applyMove(midGameBoard1, { r: 3, c: 2 }, { r: 4, c: 2 });
  assert.equal(X.sameBoard(midGameBoard, initial), false);
  assert.equal(X.validateStartingPosition(midGameBoard, X.RED).valid, true);
  assert.equal(X.validateStartingPosition(midGameBoard, X.BLACK).valid, true);

  const cameraForImport = { readyState: 1 };
  const { game: importedGame, events: importedEvents } = manager({ getCameraClient: () => cameraForImport });
  importedGame.handleVisionSnapshot(midGameBoard, { sequence: 501, stable: true });
  importedGame.startFromCamera({ humanSide: X.RED, firstTurn: X.RED, difficulty: 'hard' });
  assert.deepEqual(importedGame.state.board, midGameBoard);
  assert.equal(importedGame.state.positionSource, 'CAMERA');
  assert.equal(importedGame.state.importedVisionSequence, 501);
  assert.equal(importedGame.state.currentTurn, X.RED);
  assert.equal(importedGame.state.gameStatus, 'HUMAN_TURN');
  assert.equal(importedGame.state.difficulty, 'hard');
  assert.equal(importedGame.state.moveHistory.length, 0);
  assert.ok(importedEvents.some(event => event.type === 'GAME_STARTED_FROM_CAMERA' && event.sequence === 501));

  // Continue playing from the imported non-opening state using the camera
  // snapshot path; the move is inferred against that imported board.
  const moveFromImported = { from: { r: 5, c: 0 }, to: { r: 4, c: 0 } };
  const observedAfterImportedMove = X.applyMove(midGameBoard, moveFromImported.from, moveFromImported.to);
  importedGame.handleVisionSnapshot(observedAfterImportedMove, { sequence: 506, stable: true });
  await waitFor(() => importedGame.state.revision === 2 && importedGame.state.gameStatus === 'SYNCING_BOARD');
  assert.deepEqual(importedGame.state.moveHistory[0].from, moveFromImported.from);
  assert.equal(importedGame.state.moveHistory[0].source, 'camera-simulation');
  assert.equal(importedGame.state.moveHistory[1].piece[0], X.BLACK);

  // If the robot side is selected as the side-to-move, it starts from the
  // imported mid-game snapshot instead of falling back to the standard board.
  const { game: importedRobotFirstGame } = manager({ getCameraClient: () => cameraForImport });
  importedRobotFirstGame.handleVisionSnapshot(midGameBoard, { sequence: 505, stable: true });
  importedRobotFirstGame.startFromCamera({ humanSide: X.RED, firstTurn: X.BLACK, difficulty: 'easy' });
  await waitFor(() => importedRobotFirstGame.state.revision === 1 && importedRobotFirstGame.state.gameStatus === 'SYNCING_BOARD');
  assert.equal(importedRobotFirstGame.state.positionSource, 'CAMERA');
  assert.equal(importedRobotFirstGame.state.moveHistory[0].piece[0], X.BLACK);

  // Camera import must fail closed for partial/unknown, stale, invalid or
  // unavailable camera observations; it must not silently fall back to start.
  const partialCameraBoard = X.cloneBoard(midGameBoard);
  partialCameraBoard[0][0] = 'UNKNOWN';
  const { game: partialImportGame } = manager({ getCameraClient: () => cameraForImport });
  partialImportGame.handleVisionSnapshot(partialCameraBoard, { sequence: 502, stable: true });
  assert.throws(() => partialImportGame.startFromCamera(), /89\/90 ô/);

  const missingKingBoard = X.cloneBoard(midGameBoard);
  missingKingBoard[9][4] = null;
  const { game: invalidImportGame } = manager({ getCameraClient: () => cameraForImport });
  invalidImportGame.handleVisionSnapshot(missingKingBoard, { sequence: 503, stable: true });
  assert.throws(() => invalidImportGame.startFromCamera(), /không hợp lệ/);

  const { game: staleImportGame } = manager({ getCameraClient: () => cameraForImport });
  staleImportGame.handleVisionSnapshot(midGameBoard, { sequence: 504, stable: true });
  staleImportGame.latestVisionReceivedAt -= 20000;
  assert.throws(() => staleImportGame.startFromCamera(), /đã cũ/);

  const { game: noCameraImportGame } = manager();
  assert.throws(() => noCameraImportGame.startFromCamera(), /Camera chưa kết nối/);

  const redMove = { from: { r: 6, c: 0 }, to: { r: 5, c: 0 } };
  const redObserved = X.applyMove(initial, redMove.from, redMove.to);
  const inferredRed = X.inferSingleMove(initial, redObserved, X.RED);
  assert.equal(inferredRed.status, 'MATCH');
  assert.deepEqual(inferredRed.move, redMove);

  // Partial camera snapshot: a handful of intersections are UNKNOWN, but the
  // visible board still uniquely identifies the legal move.
  const partialObserved = X.cloneBoard(redObserved);
  [[0, 0], [0, 8], [2, 1], [2, 7], [9, 0]].forEach(([r, c]) => { partialObserved[r][c] = 'UNKNOWN'; });
  assert.equal(X.isValidObservedBoard(partialObserved), true);
  assert.equal(X.knownCellCount(partialObserved), 85);
  assert.equal(X.boardMatchesObservation(redObserved, partialObserved), true);
  const inferredPartial = X.inferSingleMoveObserved(initial, partialObserved, X.RED);
  assert.equal(inferredPartial.status, 'MATCH');
  assert.deepEqual(inferredPartial.move, redMove);
  const hiddenMoveCells = X.cloneBoard(redObserved);
  hiddenMoveCells[redMove.from.r][redMove.from.c] = 'UNKNOWN';
  hiddenMoveCells[redMove.to.r][redMove.to.c] = 'UNKNOWN';
  assert.equal(X.boardMatchesMoveObservation(redObserved, hiddenMoveCells, redMove), false);
  assert.notEqual(X.inferSingleMoveObserved(initial, hiddenMoveCells, X.RED).status, 'MATCH');

  // Normal Simulation: dashboard move -> virtual robot reply -> next human turn.
  const { game: simGame, events: simEvents } = manager();
  simGame.handleDashboardMove(redMove.from, redMove.to);
  await waitFor(() => simGame.state.gameStatus === 'HUMAN_TURN' && simGame.state.revision === 2);
  assert.equal(simGame.state.moveHistory.length, 2);
  assert.ok(simEvents.some(event => event.type === 'ROBOT_EXECUTION_DONE' && event.simulated === true));
  const redHumanMoveEvent = simEvents.find(event => event.type === 'ROBOT_TASK_STARTED');
  assert.ok(redHumanMoveEvent, 'robot reply task should be created after the human Red move');
  assert.equal(redHumanMoveEvent.humanSide, X.RED);
  assert.equal(redHumanMoveEvent.robotSide, X.BLACK);
  assert.equal(redHumanMoveEvent.piece[0], X.BLACK, 'robot source piece must always be Black');
  if (redHumanMoveEvent.capturedPiece) {
    assert.equal(redHumanMoveEvent.capturedPiece[0], X.RED, 'captured Red is only the opponent piece being removed');
  }

  // Camera-driven Simulation with camera input: infer a human move, simulate
  // robot reply, then accept the physical mirror snapshot before next turn.
  const cameraClient = { readyState: 1 };
  const cameraEvents = [];
  const cameraGame = new GameManager({
    broadcast: event => cameraEvents.push(event), sendToRole: () => {},
    getRobotClient: () => null, getCameraClient: () => cameraClient
  });
  cameraGame.handleVisionSnapshot(initial, { sequence: 1, stable: true });
  cameraGame.handleVisionSnapshot(partialObserved, { sequence: 2, stable: true });
  await waitFor(() => cameraGame.state.gameStatus === 'SYNCING_BOARD' && cameraGame.state.revision === 2);
  assert.equal(cameraGame.state.currentTurn, X.RED);
  assert.equal(cameraGame.state.moveHistory[0].source, 'camera-simulation');
  const virtualReplyBoard = X.cloneBoard(cameraGame.state.board);
  const lastRobotMove = cameraGame.state.lastMove;
  const partlyHiddenRobotMove = X.cloneBoard(virtualReplyBoard);
  partlyHiddenRobotMove[lastRobotMove.from.r][lastRobotMove.from.c] = 'UNKNOWN';
  partlyHiddenRobotMove[lastRobotMove.to.r][lastRobotMove.to.c] = 'UNKNOWN';
  cameraGame.handleVisionSnapshot(partlyHiddenRobotMove, { sequence: 3, stable: true });
  assert.equal(cameraGame.state.gameStatus, 'SYNCING_BOARD'); // Do not sync on hidden from/to cells.
  cameraGame.handleVisionSnapshot(virtualReplyBoard, { sequence: 4, stable: true });
  assert.equal(cameraGame.state.gameStatus, 'HUMAN_TURN');
  assert.equal(cameraGame.pendingSimulationSync, null);
  assert.ok(cameraEvents.some(event => event.type === 'SIMULATION_BOARD_SYNCED'));

  // Choosing Black as the human side and Black as first mover is supported.
  const { game: blackHumanGame } = manager();
  blackHumanGame.reset({ humanSide: X.BLACK, firstTurn: X.BLACK, difficulty: 'hard' });
  assert.equal(blackHumanGame.state.currentTurn, X.BLACK);
  assert.equal(blackHumanGame.state.humanSide, X.BLACK);
  assert.equal(blackHumanGame.state.robotSide, X.RED);
  assert.equal(blackHumanGame.state.difficulty, 'hard');
  const blackMove = { from: { r: 3, c: 0 }, to: { r: 4, c: 0 } };
  blackHumanGame.handleDashboardMove(blackMove.from, blackMove.to);
  await waitFor(() => blackHumanGame.state.gameStatus === 'HUMAN_TURN' && blackHumanGame.state.revision === 2);
  assert.equal(blackHumanGame.state.moveHistory[0].piece, 'b_p');
  assert.equal(blackHumanGame.state.moveHistory[1].piece[0], X.RED);

  // Camera input also follows the selected human color (not hard-coded Red).
  const blackCamera = { readyState: 1 };
  const { game: blackCameraGame } = manager({ getCameraClient: () => blackCamera });
  blackCameraGame.reset({ humanSide: X.BLACK, firstTurn: X.BLACK, difficulty: 'medium' });
  blackCameraGame.handleVisionSnapshot(initial, { sequence: 20, stable: true });
  const blackObserved = X.applyMove(initial, blackMove.from, blackMove.to);
  blackCameraGame.handleVisionSnapshot(blackObserved, { sequence: 21, stable: true });
  await waitFor(() => blackCameraGame.state.gameStatus === 'SYNCING_BOARD' && blackCameraGame.state.revision === 2);
  assert.equal(blackCameraGame.state.moveHistory[0].piece, 'b_p');
  assert.equal(blackCameraGame.state.moveHistory[0].source, 'camera-simulation');

  // The robot may move first when the selected first side is not the human side.
  const { game: robotFirstGame } = manager();
  robotFirstGame.reset({ humanSide: X.RED, firstTurn: X.BLACK, difficulty: 'easy' });
  await waitFor(() => robotFirstGame.state.gameStatus === 'HUMAN_TURN' && robotFirstGame.state.revision === 1);
  assert.equal(robotFirstGame.state.moveHistory[0].piece[0], X.BLACK);
  assert.equal(robotFirstGame.state.currentTurn, X.RED);

  // Winner representation is consistently lowercase, which the dashboard maps
  // to the correct color. A side with no legal moves loses.
  const { game: redWinnerGame, events: winnerEvents } = manager();
  redWinnerGame.state.board = Array.from({ length: 10 }, () => Array(9).fill(null));
  redWinnerGame.state.currentTurn = X.BLACK;
  await redWinnerGame.startRobotTurn(); // Black has no legal move: Red wins.
  assert.equal(redWinnerGame.snapshot().winner, 'r');
  assert.ok(winnerEvents.some(event => event.type === 'GAME_OVER' && event.winner === 'r'));

  const { game: blackWinnerGame, events: blackWinnerEvents } = manager();
  blackWinnerGame.humanSide = X.BLACK;
  blackWinnerGame.robotSide = X.RED;
  blackWinnerGame.firstTurn = X.RED;
  blackWinnerGame.state = blackWinnerGame.makeInitialState();
  blackWinnerGame.state.board = Array.from({ length: 10 }, () => Array(9).fill(null));
  blackWinnerGame.state.currentTurn = X.RED;
  await blackWinnerGame.startRobotTurn(); // Red has no legal move: Black wins.
  assert.equal(blackWinnerGame.snapshot().winner, 'b');
  assert.ok(blackWinnerEvents.some(event => event.type === 'GAME_OVER' && event.winner === 'b'));

  // Regression: an unready/disarmed hardware controller must NOT block
  // ingestion of the human's valid Red move from Camera 1. The human move is
  // committed, while the motion-only build explicitly blocks the robot reply.
  const unreadyHardwareCamera = { readyState: 1 };
  const unreadyRobot = { readyState: 1, send: () => {} };
  const { game: unreadyHardwareGame, events: unreadyHardwareEvents } = manager({
    getRobotClient: () => unreadyRobot,
    getCameraClient: () => unreadyHardwareCamera
  });
  unreadyHardwareGame.setExecutionMode('hardware');
  unreadyHardwareGame.handleVisionSnapshot(initial, { sequence: 700, stable: true });
  assert.equal(unreadyHardwareGame.cameraBaselineEstablished, true);
  assert.equal(unreadyHardwareGame.state.gameStatus, 'HUMAN_TURN');
  // No ROBOT_READY message is sent: this models the readiness reasons in the user's log.
  unreadyHardwareGame.handleVisionSnapshot(redObserved, { sequence: 701, stable: true });
  assert.equal(unreadyHardwareGame.state.board[5][0], 'r_p', 'Camera 1 Red move must update Game Manager despite UR3e NOT_READY');
  assert.equal(unreadyHardwareGame.state.board[6][0], null);
  assert.equal(unreadyHardwareGame.state.moveHistory.length, 1);
  assert.equal(unreadyHardwareGame.state.moveHistory[0].piece, 'r_p');
  assert.equal(unreadyHardwareGame.state.currentTurn, X.BLACK);
  assert.equal(unreadyHardwareGame.state.gameStatus, 'WAITING_FOR_PICK_PLACE_CAPABILITY');
  assert.equal(unreadyHardwareGame.state.robotStatus, 'MOTION_ONLY');
  assert.ok(unreadyHardwareEvents.some(event => event.type === 'HUMAN_MOVE_ACCEPTED'));
  assert.ok(unreadyHardwareEvents.some(event => event.type === 'ROBOT_TASK_BLOCKED' && event.reason === 'PICK_PLACE_DISABLED'));
  assert.equal(unreadyHardwareEvents.some(event => event.type === 'ROBOT_TASK_STARTED'), false,
    'No physical robot task may be started in motion-only mode');

  // Hardware motion-only build: ignore even a stale client claiming that it
  // has a gripper. No physical chess task may be dispatched from this build.
  const sentToRobot = [];
  const robot = { readyState: 1, send: raw => sentToRobot.push(JSON.parse(raw)) };
  const hardwareCamera = { readyState: 1 };
  const { game: hwNotReadyGame } = manager({ getRobotClient: () => robot, getCameraClient: () => hardwareCamera });
  hwNotReadyGame.setExecutionMode('hardware');
  hwNotReadyGame.handleVisionSnapshot(initial, { sequence: 9, stable: true });
  assert.throws(() => hwNotReadyGame.armHardware(true), /chưa đủ điều kiện ARM/);

  const { game: hwGame, events: hwEvents } = manager({
    sendToRole: (role, message) => { if (role === 'robot') sentToRobot.push(message); },
    getRobotClient: () => robot,
    getCameraClient: () => hardwareCamera
  });
  hwGame.setExecutionMode('hardware');
  hwGame.handleVisionSnapshot(initial, { sequence: 10, stable: true });
  // Simulate a stale/incorrect robot client falsely claiming physical
  // gripper/Pick & Place. Server-side build policy must still force both OFF.
  hwGame.handleRobotReady({
    ready: true, connected: true, robot_ip: '192.168.1.10', backend: 'ur_rtde',
    capabilities: { rtde_motion_control: true, gripper_control: true, pick_place: true },
    reasons: []
  });
  assert.equal(hwGame.robotCapabilities.gripper_control, false);
  assert.equal(hwGame.robotCapabilities.pick_place, false);
  hwGame.armHardware(true);
  assert.equal(sentToRobot[0].type, 'ARM_ROBOT_CONTROLLER');
  hwGame.handleRobotArmed({ armed: true, robot_ip: '192.168.1.10' });
  assert.equal(hwGame.state.hardwareArmed, true);
  assert.equal(hwGame.state.robotStatus, 'MOTION_ONLY');

  // Human moved Red: the only robot side is Black. The server blocks the
  // physical move because this build intentionally has no gripper driver.
  hwGame.handleVisionSnapshot(redObserved, { sequence: 11, stable: true });
  assert.equal(hwGame.state.currentTurn, X.BLACK);
  assert.equal(hwGame.state.gameStatus, 'WAITING_FOR_PICK_PLACE_CAPABILITY');
  assert.equal(hwGame.pendingRobotMove, null);
  assert.equal(sentToRobot.some(message => message.type === 'ROBOT_EXECUTE_MOVE'), false,
    'motion-only hardware build must never send a physical chess move');
  assert.ok(hwEvents.some(event => event.type === 'ROBOT_TASK_BLOCKED' && event.reason === 'PICK_PLACE_DISABLED'));
  assert.equal(hwGame.state.board[5][0], 'r_p');

  console.log('Smoke tests passed: camera import, human/robot side ownership, partial vision, legal move inference, simulation, winner codes, and motion-only hardware blocking.');
})().catch(error => { console.error(error); process.exit(1); });
