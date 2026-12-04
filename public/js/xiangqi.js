/* Shared Xiangqi rules/engine. Works in both Node.js (CommonJS) and browser. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.Xiangqi = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  const ROWS = 10;
  const COLS = 9;
  const RED = 'r';
  const BLACK = 'b';
  const INITIAL_BOARD = [
    ['b_r', 'b_n', 'b_b', 'b_a', 'b_k', 'b_a', 'b_b', 'b_n', 'b_r'],
    [null, null, null, null, null, null, null, null, null],
    [null, 'b_c', null, null, null, null, null, 'b_c', null],
    ['b_p', null, 'b_p', null, 'b_p', null, 'b_p', null, 'b_p'],
    [null, null, null, null, null, null, null, null, null],
    [null, null, null, null, null, null, null, null, null],
    ['r_p', null, 'r_p', null, 'r_p', null, 'r_p', null, 'r_p'],
    [null, 'r_c', null, null, null, null, null, 'r_c', null],
    [null, null, null, null, null, null, null, null, null],
    ['r_r', 'r_n', 'r_b', 'r_a', 'r_k', 'r_a', 'r_b', 'r_n', 'r_r']
  ];
  const PIECE_VALUE = { k: 100000, r: 900, c: 450, n: 400, b: 200, a: 200, p: 100 };

  function cloneBoard(board) { return board.map(row => row.slice()); }
  function inBounds(r, c) { return r >= 0 && r < ROWS && c >= 0 && c < COLS; }
  function otherSide(side) { return side === RED ? BLACK : RED; }
  function isValidBoard(board) {
    return Array.isArray(board) && board.length === ROWS && board.every(row =>
      Array.isArray(row) && row.length === COLS && row.every(piece =>
        piece === null || (typeof piece === 'string' && /^[rb]_[kanbrcp]$/.test(piece))
      )
    );
  }
  function sameBoard(a, b) {
    if (!isValidBoard(a) || !isValidBoard(b)) return false;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) if (a[r][c] !== b[r][c]) return false;
    return true;
  }

  // Camera observations may contain UNKNOWN cells when a piece/hand is
  // occluding an intersection or the classifier is temporarily uncertain.
  // UNKNOWN is never a legal game piece and is accepted only by vision APIs.
  function isValidObservedBoard(board) {
    return Array.isArray(board) && board.length === ROWS && board.every(row =>
      Array.isArray(row) && row.length === COLS && row.every(piece =>
        piece === null || piece === 'UNKNOWN' || (typeof piece === 'string' && /^[rb]_[kanbrcp]$/.test(piece))
      )
    );
  }

  function knownCellCount(board) {
    if (!isValidObservedBoard(board)) return 0;
    let count = 0;
    for (const row of board) for (const piece of row) if (piece !== 'UNKNOWN') count++;
    return count;
  }

  // Every known camera cell must match the expected board. UNKNOWN cells are
  // wildcards, but a minimum amount of visible evidence is required.
  function boardMatchesObservation(expectedBoard, observedBoard, minKnown = 72) {
    if (!isValidBoard(expectedBoard) || !isValidObservedBoard(observedBoard)) return false;
    if (knownCellCount(observedBoard) < minKnown) return false;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const seen = observedBoard[r][c];
      if (seen !== 'UNKNOWN' && seen !== expectedBoard[r][c]) return false;
    }
    return true;
  }

  // For a move/robot-task confirmation, the two changed intersections must be
  // explicitly visible. UNKNOWN is acceptable elsewhere, never at from/to.
  function boardMatchesMoveObservation(expectedBoard, observedBoard, move, minKnown = 72) {
    if (!boardMatchesObservation(expectedBoard, observedBoard, minKnown)) return false;
    if (!move || !move.from || !move.to) return true;
    const from = observedBoard[move.from.r]?.[move.from.c];
    const to = observedBoard[move.to.r]?.[move.to.c];
    return from !== 'UNKNOWN' && to !== 'UNKNOWN';
  }
  function palaceContains(side, r, c) {
    return c >= 3 && c <= 5 && (side === RED ? r >= 7 && r <= 9 : r >= 0 && r <= 2);
  }

  function pseudoMoves(board, r, c) {
    const piece = board[r]?.[c];
    if (!piece) return [];
    const side = piece[0];
    const type = piece[2];
    const moves = [];
    const add = (nr, nc) => {
      if (!inBounds(nr, nc)) return false;
      const target = board[nr][nc];
      if (target === null) { moves.push({ r: nr, c: nc }); return true; }
      if (target[0] !== side) moves.push({ r: nr, c: nc });
      return false;
    };

    switch (type) {
      case 'k': {
        for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
          const nr = r + dr, nc = c + dc;
          if (palaceContains(side, nr, nc)) add(nr, nc);
        }
        // Flying general capture: the opposing king is visible on the same file.
        for (let nr = r + (side === RED ? -1 : 1); nr >= 0 && nr < ROWS; nr += (side === RED ? -1 : 1)) {
          if (board[nr][c] !== null) {
            if (board[nr][c] === `${otherSide(side)}_k`) moves.push({ r: nr, c });
            break;
          }
        }
        break;
      }
      case 'a': {
        for (const [dr, dc] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
          const nr = r + dr, nc = c + dc;
          if (palaceContains(side, nr, nc)) add(nr, nc);
        }
        break;
      }
      case 'b': {
        for (const [dr, dc] of [[-2,-2],[-2,2],[2,-2],[2,2]]) {
          const nr = r + dr, nc = c + dc;
          const eyeR = r + dr / 2, eyeC = c + dc / 2;
          const staysOwnSide = side === RED ? nr >= 5 : nr <= 4;
          if (inBounds(nr, nc) && staysOwnSide && board[eyeR][eyeC] === null) add(nr, nc);
        }
        break;
      }
      case 'n': {
        const horseSteps = [
          [-2,-1,-1,0],[-2,1,-1,0],[2,-1,1,0],[2,1,1,0],
          [-1,-2,0,-1],[1,-2,0,-1],[-1,2,0,1],[1,2,0,1]
        ];
        for (const [dr, dc, lr, lc] of horseSteps) {
          const nr = r + dr, nc = c + dc;
          if (inBounds(nr, nc) && board[r + lr][c + lc] === null) add(nr, nc);
        }
        break;
      }
      case 'r': {
        for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
          let nr = r + dr, nc = c + dc;
          while (inBounds(nr, nc)) {
            if (!add(nr, nc)) break;
            nr += dr; nc += dc;
          }
        }
        break;
      }
      case 'c': {
        for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
          let nr = r + dr, nc = c + dc, screenFound = false;
          while (inBounds(nr, nc)) {
            const target = board[nr][nc];
            if (!screenFound) {
              if (target === null) moves.push({ r: nr, c: nc });
              else screenFound = true;
            } else if (target !== null) {
              if (target[0] !== side) moves.push({ r: nr, c: nc });
              break;
            }
            nr += dr; nc += dc;
          }
        }
        break;
      }
      case 'p': {
        const forward = side === RED ? -1 : 1;
        add(r + forward, c);
        const crossedRiver = side === RED ? r <= 4 : r >= 5;
        if (crossedRiver) { add(r, c - 1); add(r, c + 1); }
        break;
      }
    }
    return moves;
  }

  function findKing(board, side) {
    const code = `${side}_k`;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) if (board[r][c] === code) return { r, c };
    return null;
  }

  function isInCheck(board, side) {
    const king = findKing(board, side);
    if (!king) return true;
    const enemy = otherSide(side);
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const piece = board[r][c];
      if (piece && piece[0] === enemy) {
        if (pseudoMoves(board, r, c).some(m => m.r === king.r && m.c === king.c)) return true;
      }
    }
    return false;
  }

  function applyMove(board, from, to) {
    const next = cloneBoard(board);
    next[to.r][to.c] = next[from.r][from.c];
    next[from.r][from.c] = null;
    return next;
  }

  function legalMovesForPiece(board, r, c) {
    const piece = board[r]?.[c];
    if (!piece) return [];
    const side = piece[0];
    return pseudoMoves(board, r, c).filter(to => !isInCheck(applyMove(board, { r, c }, to), side));
  }

  function allLegalMoves(board, side) {
    const result = [];
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      if (board[r][c] && board[r][c][0] === side) {
        for (const to of legalMovesForPiece(board, r, c)) result.push({ from: { r, c }, to });
      }
    }
    return result;
  }

  // Validate a complete camera-imported position before it becomes the
  // authoritative game state. The user-selected sideToMove represents the
  // side whose turn it is now (not necessarily the side that moved last).
  function validateStartingPosition(board, sideToMove) {
    if (!isValidBoard(board)) {
      return { valid: false, code: 'INVALID_BOARD', message: 'Bàn cờ phải là ma trận 10x9, ô trống dùng null và không được còn UNKNOWN.' };
    }
    if (![RED, BLACK].includes(sideToMove)) {
      return { valid: false, code: 'INVALID_SIDE_TO_MOVE', message: 'Hãy chọn Đỏ hoặc Đen là bên đang tới lượt đi.' };
    }

    const limits = { k: 1, a: 2, b: 2, n: 2, r: 2, c: 2, p: 5 };
    const counts = {
      [RED]: { k: 0, a: 0, b: 0, n: 0, r: 0, c: 0, p: 0 },
      [BLACK]: { k: 0, a: 0, b: 0, n: 0, r: 0, c: 0, p: 0 }
    };
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const piece = board[r][c];
        if (!piece) continue;
        counts[piece[0]][piece[2]] += 1;
      }
    }

    for (const side of [RED, BLACK]) {
      for (const [pieceType, maximum] of Object.entries(limits)) {
        const actual = counts[side][pieceType];
        if (actual > maximum || (pieceType === 'k' && actual !== 1)) {
          return {
            valid: false,
            code: 'INVALID_PIECE_COUNTS',
            message: `Số lượng quân ${side === RED ? 'Đỏ' : 'Đen'} không hợp lệ: ${pieceType}=${actual}, giới hạn ${maximum}. Kiểm tra lại nhận diện camera.`
          };
        }
      }
    }

    const redKing = findKing(board, RED);
    const blackKing = findKing(board, BLACK);
    if (!palaceContains(RED, redKing.r, redKing.c) || !palaceContains(BLACK, blackKing.r, blackKing.c)) {
      return { valid: false, code: 'KING_OUTSIDE_PALACE', message: 'Tướng phải nằm trong cung của phe tương ứng. Kiểm tra hướng camera và nhãn quân.' };
    }

    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const piece = board[r][c];
        if (!piece) continue;
        const side = piece[0];
        if (piece[2] === 'a' && !palaceContains(side, r, c)) {
          return { valid: false, code: 'ADVISOR_OUTSIDE_PALACE', message: 'Có quân Sĩ nằm ngoài cung. Có thể camera đã nhận diện nhầm quân hoặc xoay bàn cờ.' };
        }
        if (piece[2] === 'b' && (side === RED ? r < 5 : r > 4)) {
          return { valid: false, code: 'ELEPHANT_CROSSED_RIVER', message: 'Có quân Tượng vượt sông, không phải vị trí hợp lệ trong cờ tướng.' };
        }
      }
    }

    const redChecked = isInCheck(board, RED);
    const blackChecked = isInCheck(board, BLACK);
    if (redChecked && blackChecked) {
      return { valid: false, code: 'BOTH_KINGS_IN_CHECK', message: 'Hai Tướng cùng bị chiếu. Vị trí này không hợp lệ hoặc detector đang nhận diện sai.' };
    }
    if (isInCheck(board, otherSide(sideToMove))) {
      return {
        valid: false,
        code: 'TURN_SIDE_MISMATCH',
        message: `Tướng ${otherSide(sideToMove) === RED ? 'Đỏ' : 'Đen'} đang bị chiếu. Có thể bạn đã chọn sai bên đang tới lượt; hãy thử chọn ${sideToMove === RED ? 'Đen' : 'Đỏ'}.`
      };
    }

    const legalMoves = allLegalMoves(board, sideToMove);
    if (legalMoves.length === 0) {
      return {
        valid: true,
        terminal: true,
        winner: otherSide(sideToMove),
        legalMoveCount: 0,
        message: `${sideToMove === RED ? 'Đỏ' : 'Đen'} không còn nước đi hợp lệ; ván cờ đã kết thúc.`
      };
    }

    return { valid: true, terminal: false, legalMoveCount: legalMoves.length };
  }

  function inferSingleMoveObserved(oldBoard, observedBoard, side, minKnown = 72) {
    if (!isValidBoard(oldBoard) || !isValidObservedBoard(observedBoard)) return { status: 'INVALID_BOARD', candidates: [] };
    const known = knownCellCount(observedBoard);
    if (known < minKnown) return { status: 'INSUFFICIENT_OBSERVATIONS', candidates: [], knownCells: known };
    const candidates = [];
    for (const move of allLegalMoves(oldBoard, side)) {
      if (boardMatchesMoveObservation(applyMove(oldBoard, move.from, move.to), observedBoard, move, minKnown)) candidates.push(move);
    }
    if (candidates.length === 1) return { status: 'MATCH', move: candidates[0], candidates, knownCells: known };
    if (candidates.length === 0) return { status: 'NO_MATCH', candidates, knownCells: known };
    return { status: 'AMBIGUOUS', candidates, knownCells: known };
  }

  function inferSingleMove(oldBoard, observedBoard, side) {
    if (!isValidBoard(observedBoard)) return { status: 'INVALID_BOARD', candidates: [] };
    return inferSingleMoveObserved(oldBoard, observedBoard, side, ROWS * COLS);
  }

  function evaluate(board) {
    let score = 0;
    for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
      const p = board[r][c];
      if (!p) continue;
      const value = PIECE_VALUE[p[2]] || 0;
      score += p[0] === RED ? value : -value;
      if (p[2] === 'p') {
        const advance = p[0] === RED ? (6 - r) : (r - 3);
        score += (p[0] === RED ? 1 : -1) * Math.max(0, advance) * 7;
        if ((p[0] === RED && r <= 4) || (p[0] === BLACK && r >= 5)) score += p[0] === RED ? 18 : -18;
      }
      if (p[2] === 'n' || p[2] === 'c') score += (4 - Math.abs(4 - c)) * (p[0] === RED ? 2 : -2);
    }
    return score;
  }

  function minimax(board, depth, alpha, beta, sideToMove) {
    const moves = allLegalMoves(board, sideToMove);
    if (depth <= 0 || moves.length === 0) {
      if (moves.length === 0) return { score: sideToMove === RED ? -1000000 : 1000000, move: null };
      return { score: evaluate(board), move: null };
    }
    const maximizing = sideToMove === RED;
    let bestScore = maximizing ? -Infinity : Infinity;
    let bestMove = null;
    for (const move of moves) {
      const next = applyMove(board, move.from, move.to);
      const result = minimax(next, depth - 1, alpha, beta, otherSide(sideToMove));
      if ((maximizing && result.score > bestScore) || (!maximizing && result.score < bestScore)) {
        bestScore = result.score;
        bestMove = move;
      }
      if (maximizing) alpha = Math.max(alpha, bestScore);
      else beta = Math.min(beta, bestScore);
      if (beta <= alpha) break;
    }
    return { score: bestScore, move: bestMove };
  }

  function bestMove(board, side, depth = 2) {
    const result = minimax(board, depth, -Infinity, Infinity, side);
    return result.move;
  }

  function boardToFenLike(board) {
    return board.map(row => row.map(p => p || '.').join(',')).join('/');
  }

  return {
    ROWS, COLS, RED, BLACK, INITIAL_BOARD, PIECE_VALUE,
    cloneBoard, isValidBoard, isValidObservedBoard, knownCellCount, sameBoard,
    boardMatchesObservation, boardMatchesMoveObservation, otherSide, pseudoMoves,
    isInCheck, applyMove, legalMovesForPiece, allLegalMoves,
    inferSingleMove, inferSingleMoveObserved, validateStartingPosition, evaluate, bestMove, boardToFenLike
  };
});
