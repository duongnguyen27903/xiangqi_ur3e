'use strict';

const sleep = (ms) => new Promise(resolve => setTimeout(resolve, ms));

/**
 * Drop-in robot abstraction.
 * The game manager only depends on executeMove(command, onProgress).
 * Replace this adapter with a UR3e/ROS 2 adapter later; keep the message contract.
 */
class SimulatedRobotAdapter {
  constructor(options = {}) {
    this.stepDelayMs = options.stepDelayMs ?? 650;
    this.busy = false;
    this.status = 'IDLE';
  }

  async executeMove(command, onProgress = () => {}) {
    if (this.busy) throw new Error('Robot simulator is busy');
    this.busy = true;
    const from = command.from;
    const to = command.to;
    const phases = [
      { phase: 'MOVING_TO_SOURCE', target: from, message: 'Đưa đầu gắp đến quân nguồn' },
      { phase: 'PICK_SIMULATED', target: from, message: 'Mô phỏng lấy quân (không điều khiển gripper thật)' },
      { phase: 'LIFTING', target: from, message: 'Nâng quân cờ lên' },
      { phase: 'MOVING_TO_TARGET', target: to, message: 'Di chuyển đến ô đích' },
      { phase: 'PLACE_SIMULATED', target: to, message: 'Mô phỏng đặt quân (không điều khiển gripper thật)' },
      { phase: 'RETURNING_HOME', target: null, message: 'Trở về vị trí chờ' }
    ];
    try {
      this.status = 'EXECUTING';
      for (let i = 0; i < phases.length; i++) {
        const item = phases[i];
        onProgress({
          taskId: command.taskId,
          phase: item.phase,
          message: item.message,
          target: item.target,
          progress: Math.round(((i + 1) / phases.length) * 100)
        });
        await sleep(this.stepDelayMs);
      }
      this.status = 'IDLE';
      return { success: true, taskId: command.taskId };
    } finally {
      this.busy = false;
      if (this.status !== 'IDLE') this.status = 'ERROR';
    }
  }

  getStatus() { return this.status; }
}

module.exports = { SimulatedRobotAdapter };
