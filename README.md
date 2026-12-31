# Deepfake video detection with a Quantum LSTM (hybrid classical-quantum)

A frozen ResNet50 encodes face crops from each video frame, and a **Quantum LSTM** (QLSTM) models how they change over time. Every LSTM gate is a small variational quantum circuit, simulated with PennyLane. The QLSTM is compared with classical LSTM and GRU baselines on the same features.

Everything is in [qlstm_deepfake.py](qlstm_deepfake.py).

## Pipeline

```
video ──► 16 uniformly spaced frames (OpenCV, longest side ≤ 640 px)
      ──► MTCNN face crop 224×224, margin 20 (facenet-pytorch); if no face: reuse previous face / centre crop
      ──► frozen MobileNetV2 (ImageNet, classifier = Identity) → 1280-d per frame   [cached to disk once]
          (--backbone resnet50 gives the original 2048-d ResNet50 features)
      ──► Dropout(0.3) → Linear(1280→16) → ReLU
      ──► QLSTM (hidden 16) ── or ── nn.LSTM / nn.GRU baseline
      ──► Linear(hidden→1) → logit (BCEWithLogitsLoss, class-balanced pos_weight)
```

**The QLSTM cell** runs once per frame:

```
v      = [x_t, h_{t-1}]                       (32)
angles = tanh(Linear(32→4)(v)) · π/2          (4 qubits)
for gate in {forget, input, update, output}:
    q_gate = VQC_gate(angles)                 AngleEmbedding(RY) → BasicEntanglerLayers(2 layers) → ⟨Z⟩ on each qubit
    gate   = σ or tanh( Linear(4→16)(q_gate) )
c_t = f ⊙ c_{t-1} + i ⊙ u ;   h_t = o ⊙ tanh(c_t)
```

The circuit weights start near zero (N(0, 0.1)), so each circuit begins close to the identity. This reduces the risk of barren plateaus.

The simulator is `default.qubit` with backprop. `lightning.qubit` with adjoint differentiation is also supported, and `selftest` times both.

## Data and splits

- **Dataset:** Celeb-DF v1, extracted to `data/Celeb-DF-v1/`. It has 158 Celeb-real, 250 YouTube-real and 795 Celeb-synthesis videos.
- **Labels:** real = 0, fake = 1.
- **Test:** the official `List_of_testing_videos.txt` (100 videos: 38 real, 62 fake).
- **Validation:** about 18 % of the remaining videos, split **by identity** (`id0_*`, `id0_id16_*` → group `id0`), so no person appears in both train and validation.
- **Train:** everything else.
- The split is saved in `cache/celebdf/splits.json` and stays fixed for every model and seed.
- Splitting is always done by whole video, never by frame.

**Cross-dataset test:** this needs FF++, which is not downloaded yet. Arrange it as `data/ffpp/real/…` and `data/ffpp/fake/…`, then run:

```powershell
python qlstm_deepfake.py extract --dataset folders --root data\ffpp --cache cache\ffpp
python qlstm_deepfake.py train   --cache cache\ffpp --model qlstm --tag ffpp
python qlstm_deepfake.py cross   --ckpt runs\qlstm_h16_s0_ffpp\best.pt --cache cache\celebdf
```

## Setup (Windows, CPU only)

```powershell
# Python 3.11, per-user install
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install facenet-pytorch --no-deps      # its metadata pins an old torch
```

## Reproduce

```powershell
python qlstm_deepfake.py selftest                                   # wiring check + timing
tar -xf "Celeb-DF v1.zip" -C data\Celeb-DF-v1
.\resume.ps1 -Threads 2        # runs run_all.sh in WSL: extract → baselines → QLSTM → report (resumable)

# or step by step (inside WSL):
python qlstm_deepfake.py extract --dataset celebdf --root data/Celeb-DF-v1 --cache cache/celebdf_mobilenet_v2 \
       --backbone mobilenet_v2 --splits-from cache/celebdf/splits.json
python qlstm_deepfake.py train --cache cache/celebdf_mobilenet_v2 --model qlstm --hidden 16 --seed 0   # → runs/mobilenet_v2/qlstm_h16_s0/
python qlstm_deepfake.py report --runs runs/mobilenet_v2 --out results/mobilenet_v2
python qlstm_deepfake.py predict --ckpt runs/mobilenet_v2/qlstm_h16_s0/best.pt some_video.mp4
```

**Training settings:**
- Adam with lr 1e-3 and weight decay 1e-4, batch size 8, gradient clipping at 1.0.
- Up to 20 epochs, stopping early after 5 epochs without improvement in validation AUC.
- The checkpoint with the best validation AUC is kept.
- Results are reported at a threshold of 0.5, and at a threshold chosen on the validation set to maximise F1.

## Results

Setup: MobileNetV2 backbone (frozen), Celeb-DF v1, official test split (100 videos: 38 real, 62 fake). Mean ± sample std over 3 seeds. Full table: [results/mobilenet_v2/results.md](results/mobilenet_v2/results.md). Plots: `roc_test.png`, `curves_*.png`.

| Model | Temporal params | Val AUC | Test AUC | Test acc @0.5 | Test balanced acc @0.5 | Test F1 @0.5 | s / epoch (CPU) |
|---|---|---|---|---|---|---|---|
| **QLSTM** (4 qubits, 2 layers) | **501** | 0.846 ± 0.008 | 0.851 ± **0.007** | 0.750 ± 0.010 | 0.764 ± 0.014 | 0.777 ± 0.008 | 104 |
| LSTM h6 (parameter-matched) | 583 | 0.837 ± 0.006 | 0.854 ± 0.033 | 0.767 ± 0.025 | 0.781 ± 0.008 | 0.791 ± 0.038 | 0.8 |
| GRU h16 | 1,649 | 0.848 ± 0.007 | 0.866 ± 0.022 | 0.777 ± 0.035 | 0.777 ± 0.020 | 0.809 ± 0.045 | 0.8 |
| LSTM h16 | 2,193 | 0.845 ± 0.006 | 0.826 ± 0.029 | 0.750 ± 0.026 | 0.763 ± 0.004 | 0.776 ± 0.045 | 0.7 |

**Findings:**
- **The QLSTM is competitive.** Its test AUC (0.851) is within the seed-to-seed spread of the parameter-matched LSTM (0.854) and the GRU (0.866), and above the larger LSTM h16 (0.826). It does this with the fewest parameters.
- **It is the most stable across seeds.** Its test AUC std is 0.007, against 0.022–0.033 for the classical models.
- **No quantum advantage is shown.** With 100 test videos, AUC differences of about 0.02 are within noise.
- **It is about 130× slower per epoch**, because every frame runs 4 simulated circuits.
- **All models overfit after about 5–11 epochs.** Validation loss rises while training AUC passes 0.95, and early stopping on validation AUC handles this.
- **The tuned threshold is not used for headline numbers.** Thresholds tuned for F1 on validation tend to be very low (0.01–0.10), because fakes are about 2/3 of the data. Accuracy at 0.5, balanced accuracy and AUC are the headline metrics.

The partially extracted ResNet50 features (623 / 1203 videos, `cache/celebdf`) are kept. Running
`.\resume.ps1 -Backbone resnet50` finishes them and produces `results/resnet50/`, for a backbone comparison
on identical splits.

## Limitations

- **Simulation only.** The quantum circuits run on a classical simulator, and nothing here claims a quantum advantage. With 4 qubits the circuits are easy to simulate classically.
- **Most of the detection power comes from the frozen CNN features.** The temporal model is small by design.
- **Small test set.** The official Celeb-DF v1 test split has only 100 videos, so test metrics have high variance. Use the spread across seeds and the cross-dataset test before drawing conclusions.
- **Ideas for improving results:**
  - Fine-tune the last ResNet block.
  - Use more frames per video.
  - Add compression, blur or brightness augmentation before feature extraction.
