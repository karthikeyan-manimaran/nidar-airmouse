#!/bin/bash
# =============================================================================
#  Survivor detector on the Orin NX: check PyTorch/CUDA + ultralytics, then export
#  models/NIDAR_survivor_FINAL_stageB.pt to a TensorRT engine (FP16, 640).
#  TensorRT engines only run on the machine that built them -> run this ON THE ORIN.
#
#     ~/nidar/scripts/setup_survivor_model.sh          check + export (takes ~5-15 min)
#     ~/nidar/scripts/setup_survivor_model.sh --check  only check
#
#  JetPack 5 (Python 3.8): PyTorch must be NVIDIA's Jetson wheel (pip's torch has no CUDA on Jetson):
#    https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/
#  then:  pip3 install ultralytics      (pip may try to replace torch - if so: pip3 install --no-deps ultralytics
#                                         and install its small deps from the error messages)
# =============================================================================
set -e
WS="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
PT="$WS/models/NIDAR_survivor_FINAL_stageB.pt"
ENGINE="${PT%.pt}.engine"
mkdir -p "$WS/models"
[ -f "$PT" ] || { echo "[model] $PT missing - copy it from the laptop:"; echo "  scp ~/nidar/models/NIDAR_survivor_FINAL_stageB.pt holybro-nx@<orin-ip>:~/nidar/models/"; exit 1; }

python3 - <<'EOF' || { echo "[model] fix the items above first"; exit 1; }
import sys
ok = True
try:
    import torch
    cuda = torch.cuda.is_available()
    print(f"[model] torch {torch.__version__}  CUDA: {'yes - ' + torch.cuda.get_device_name(0) if cuda else 'NO'}")
    if not cuda:
        print("[model]   -> install NVIDIA's PyTorch wheel for JetPack (see the top of this script)")
        ok = False
except ImportError:
    print("[model] torch: NOT installed -> NVIDIA's PyTorch wheel for JetPack (see the top of this script)")
    ok = False
try:
    import ultralytics
    print(f"[model] ultralytics {ultralytics.__version__}")
except ImportError:
    print("[model] ultralytics: NOT installed -> pip3 install ultralytics")
    ok = False
try:
    import tensorrt
    print(f"[model] TensorRT {tensorrt.__version__}")
except ImportError:
    print("[model] TensorRT python: NOT found (JetPack ships it: sudo apt install python3-libnvinfer)")
    ok = False
sys.exit(0 if ok else 1)
EOF
[ "$1" = "--check" ] && exit 0

if [ -f "$ENGINE" ]; then
  echo "[model] engine exists: $ENGINE (delete it to rebuild)"
else
  echo "[model] exporting TensorRT FP16 engine (5-15 min on the Orin) ..."
  cd "$WS/models"
  yolo export model="$PT" format=engine half=True imgsz=640 device=0
fi
python3 - "$ENGINE" <<'EOF'
import sys, time, numpy as np
from ultralytics import YOLO
m = YOLO(sys.argv[1], task="segment")
img = np.zeros((360, 640, 3), np.uint8)
m.predict(img, imgsz=640, verbose=False)
t = time.time()
for _ in range(20):
    m.predict(img, imgsz=640, verbose=False)
print(f"[model] OK: classes {m.names}, {20 / (time.time() - t):.1f} frames/s")
EOF
