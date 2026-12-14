#!/bin/bash
# =============================================================================
#  Obstacle avoidance from power-up: install the systemd USER service nidar-avoid.
#  Battery in -> Orin boots -> MAVROS + RPLidar + obstacle bridge start on their own
#  (~1 min) -> PX4 collision prevention stops the drone before a wall in POSITION
#  mode, whether you fly it on the RC or explore.sh flies it.
#
#     ~/nidar/scripts/install_avoid_service.sh            install + enable + start
#     ~/nidar/scripts/install_avoid_service.sh --remove   disable + remove
#
#  explore.sh, square_test.sh and nidar.sh stop the service (they need the Pixhawk
#  serial port and the lidar) and explore.sh / square_test.sh start it again when
#  they end.  Status / log:
#     systemctl --user status nidar-avoid
#     journalctl --user -u nidar-avoid -f
# =============================================================================
set -e
WS="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
UNIT_DIR="$HOME/.config/systemd/user"
UNIT="$UNIT_DIR/nidar-avoid.service"

if [ "$1" = "--remove" ]; then
  systemctl --user disable --now nidar-avoid 2>/dev/null || true
  rm -f "$UNIT"
  systemctl --user daemon-reload
  echo "[avoid] nidar-avoid removed"
  exit 0
fi

mkdir -p "$UNIT_DIR"
cat > "$UNIT" <<EOF
[Unit]
Description=NIDAR lidar obstacle avoidance (PX4 collision prevention) from power-up
After=default.target

[Service]
Type=simple
ExecStart=$WS/scripts/explore.sh --avoid-only
Restart=always
RestartSec=5
KillSignal=SIGINT
SuccessExitStatus=1 130 SIGINT SIGTERM
TimeoutStopSec=15

[Install]
WantedBy=default.target
EOF

# user services start at boot only with lingering (no login needed)
loginctl show-user "$USER" -p Linger 2>/dev/null | grep -q yes || sudo loginctl enable-linger "$USER"
systemctl --user daemon-reload
systemctl --user enable --now nidar-avoid
echo "[avoid] nidar-avoid installed: starts at every boot.  status: systemctl --user status nidar-avoid"
