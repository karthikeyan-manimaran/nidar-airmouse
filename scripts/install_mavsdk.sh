#!/bin/bash
# Install MAVSDK-Python on the Orin (JetPack 5 / Ubuntu 20.04 / Python 3.8).
#   ~/nidar/scripts/install_mavsdk.sh
# The pip wheel bundles mavsdk_server for aarch64, nothing to build.
# Test afterwards:  python3 ~/nidar/scripts/mavsdk_test.py            (serial TELEM2 = /dev/ttyTHS0)
#                   python3 ~/nidar/scripts/mavsdk_test.py udp://:14541   (any other MAVSDK URL)
set -e
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "[mavsdk] installing python3-pip (needs sudo)"
  sudo apt-get update -q
  sudo apt-get install -y -q python3-pip
fi
python3 -m pip install --user --upgrade pip
python3 -m pip install --user mavsdk
python3 - <<'EOF'
import mavsdk, os, glob
print("MAVSDK-Python", getattr(mavsdk, "__version__", "?"), "installed at", os.path.dirname(mavsdk.__file__))
srv = glob.glob(os.path.join(os.path.dirname(mavsdk.__file__), "bin", "mavsdk_server*"))
print("bundled server:", srv[0] if srv else "NOT FOUND")
EOF
