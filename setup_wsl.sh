#!/usr/bin/env bash
# One-time environment setup inside WSL2 Ubuntu (the project lives on D: -> /mnt/d/project).
# The Python environment is created in the Linux home directory (fast ext4 disk),
# the data and cache stay on D:.
set -euo pipefail

sudo apt-get update -y
sudo apt-get install -y python3-venv python3-pip libgl1 libglib2.0-0 ffmpeg

VENV="$HOME/qlstm-venv"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pennylane pennylane-lightning opencv-python-headless scikit-learn tqdm pillow matplotlib
pip install facenet-pytorch --no-deps   # its metadata pins an old torch
python -c "import torch, torchvision, pennylane, cv2, sklearn, facenet_pytorch, matplotlib; \
print('OK torch', torch.__version__, '| pennylane', pennylane.__version__, '| cv2', cv2.__version__, '| threads', torch.get_num_threads())"
pip freeze > /mnt/d/project/requirements.lock.txt
echo "Environment ready: source $VENV/bin/activate"
