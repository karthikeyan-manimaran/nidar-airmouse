#!/bin/bash
# Closed-loop simulation of the exploration mission (laptop, ROS 2 Humble/Foxy, no Gazebo).
#   sim/run_sim.sh                         15 x 15 m arena: 42 rooms, 6 survivors, 4 clutter boxes, 1 cm walls
#   sim/run_sim.sh arena --seed 7 --wall-cm 5
#   sim/run_sim.sh maze --n 5 --rooms 2 --seed 14 --survivors 4
#   EXPLORE_ARGS="-p speed:=0.35" sim/run_sim.sh      extra explore node parameters
# Runs in REAL TIME (a full 15 x 15 m arena: <= 15 min of flight), then renders the video:
#   sim/out/<world>_<time>.mp4 (+ _final.png) and the node's report sim/out/explore_*_map.png / _survivors.csv
set -e
SIM="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
WS="$(dirname "$SIM")"
WORLD=${1:-arena}; shift || true
OUT="$SIM/out"; mkdir -p "$OUT"
if pgrep -f "[m]ock_px4_sim.py" >/dev/null; then
    echo "[sim] another mock_px4_sim.py is still running (same ROS domain -> mixed-up runs): pkill -f mock_px4_sim" >&2
    exit 1
fi
STAMP=$(date +%Y%m%d_%H%M%S)
REC="$OUT/${WORLD}_${STAMP}.pkl"
for d in /opt/ros/humble /opt/ros/foxy; do [ -f $d/setup.bash ] && { set +u; source $d/setup.bash; break; }; done
source "$WS/install/setup.bash"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-77} ROS_LOG_DIR="$OUT/roslog"
# whole flight (take-off -> landed) inside FLIGHT s: the node stops exploring in time to get home
if [ "$WORLD" = arena ]; then FENCE=21; FLIGHT=900; else FENCE=12; FLIGHT=600; fi
REC="$REC" python3 "$SIM/mock_px4_sim.py" "$WORLD" "$@" > "$OUT/sim_$STAMP.log" 2>&1 &
SIMPID=$!
trap 'kill $SIMPID 2>/dev/null || true' EXIT
sleep 3
echo "[sim] $(head -1 "$OUT/sim_$STAMP.log")"
echo "[sim] flying (real time) - follow: tail -f $OUT/explore_$STAMP.log"
(cd "$OUT" && HOME="$OUT" ros2 run nidar_nav explore --ros-args -p geofence:=$FENCE.0 -p explore_time:=$FLIGHT.0 \
    -p timeout:=$FLIGHT.0 $EXPLORE_ARGS > "$OUT/explore_$STAMP.log" 2>&1) || true
wait $SIMPID || true
grep -E "^(FLIGHT|LOCALISATION|RESULT|ROOMS|SURVIVORS|LIDAR)" "$OUT/sim_$STAMP.log" || tail -5 "$OUT/sim_$STAMP.log"
python3 "$SIM/render_video.py" "$REC" "$OUT/${WORLD}_${STAMP}.mp4" 10
echo "[sim] video: $OUT/${WORLD}_${STAMP}.mp4"
