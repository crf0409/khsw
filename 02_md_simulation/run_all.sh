#!/bin/bash
# 批量启动所有MD模拟
# 3张GPU并行运行4次模拟（2蛋白×2温度，各200ns）
# sim1-sim3并行，sim4等GPU 0空闲后启动

set -e
cd "$(dirname "$0")"
PROJECT_ROOT="$(dirname "$(pwd)")"
SCRIPT="$PROJECT_ROOT/02_md_simulation/run_md.py"
LOG_DIR="$PROJECT_ROOT/02_md_simulation/logs"
mkdir -p "$LOG_DIR"

echo "=============================="
echo "大豆蛋白酸热MD模拟 - 批量启动"
echo "=============================="
echo "项目目录: $PROJECT_ROOT"
echo ""

# ─── 第一轮: 3个模拟并行 (GPU 0,1,2) ───
echo "[Round 1] 启动3个模拟 (GPU 0,1,2)..."

# sim1: 3AUP 353K 200ns → GPU 0
echo "  sim1: 3AUP 353K 200ns → GPU 0"
nohup python "$SCRIPT" --protein 3AUP --temp 353 --duration 200 --gpu 0 \
    > "$LOG_DIR/sim1_3AUP_353K.log" 2>&1 &
PID1=$!
echo "    PID: $PID1"

# sim2: 3AUP 368K 200ns → GPU 1
echo "  sim2: 3AUP 368K 200ns → GPU 1"
nohup python "$SCRIPT" --protein 3AUP --temp 368 --duration 200 --gpu 1 \
    > "$LOG_DIR/sim2_3AUP_368K.log" 2>&1 &
PID2=$!
echo "    PID: $PID2"

# sim3: 1OD5 353K 200ns → GPU 2
echo "  sim3: 1OD5 353K 200ns → GPU 2"
nohup python "$SCRIPT" --protein 1OD5 --temp 353 --duration 200 --gpu 2 \
    > "$LOG_DIR/sim3_1OD5_353K.log" 2>&1 &
PID3=$!
echo "    PID: $PID3"

echo ""
echo "等待第一轮完成..."
echo "  监控进度: tail -f $LOG_DIR/sim*.log"
echo ""

# 等待GPU 0空闲（sim1完成）
wait $PID1
echo "[sim1完成] 3AUP 353K 200ns"

# ─── 第二轮: sim4使用GPU 0 ───
echo ""
echo "[Round 2] 启动sim4 (GPU 0)..."

# sim4: 1OD5 368K 200ns → GPU 0
echo "  sim4: 1OD5 368K 200ns → GPU 0"
nohup python "$SCRIPT" --protein 1OD5 --temp 368 --duration 200 --gpu 0 \
    > "$LOG_DIR/sim4_1OD5_368K.log" 2>&1 &
PID4=$!
echo "    PID: $PID4"

# 等待所有完成
wait $PID2 $PID3
echo "[sim2,sim3完成]"
wait $PID4
echo "[sim4完成]"

echo ""
echo "=============================="
echo "所有MD模拟完成!"
echo "=============================="
echo ""
echo "轨迹目录:"
echo "  3AUP_353K: $PROJECT_ROOT/02_md_simulation/trajectories/3AUP_353K_200ns/"
echo "  3AUP_368K: $PROJECT_ROOT/02_md_simulation/trajectories/3AUP_368K_200ns/"
echo "  1OD5_353K: $PROJECT_ROOT/02_md_simulation/trajectories/1OD5_353K_200ns/"
echo "  1OD5_368K: $PROJECT_ROOT/02_md_simulation/trajectories/1OD5_368K_200ns/"
echo ""
echo "下一步: python $PROJECT_ROOT/03_analysis/analyze_trajectory.py"
