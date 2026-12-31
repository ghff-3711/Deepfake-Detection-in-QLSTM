# Status (2026-12-12): MobileNetV2 experiment COMPLETE

All 12 runs are finished: QLSTM, LSTM h6, LSTM h16 and GRU h16, with 3 seeds each.
- The final table and plots are in `results/mobilenet_v2/`, and a summary is in README.md under "Results".
- Everything is backed up to `C:\Users\Mergin Reja Martin\qlstm_backup`.

Report:
- PDF: `report/QLSTM_deepfake_detection_report.pdf` (7 pages, A4).
- Page source: `report/index.html` (re-render it with headless Edge).
- Online (private): https://claude.ai/artifact/Wrwej3zAV4LUd6uQGsq8qA

Optional next steps:
- ResNet50 comparison: 623/1203 extracted. Finish it with `.\resume.ps1 -Threads 1 -Backbone resnet50`.
- Cross-dataset test: needs FF++.
- More frames per video, or more seeds.

---
# Earlier resume notes (2026-12-05)

## Latest stop (2026-12-09, stopped by the user because the laptop was hot)
- All 9 baselines are done. QLSTM seeds 0 and 1 are done (test AUC 0.851 and 0.843).
- Only QLSTM seed 2 remains (~30 min). It restarts from scratch, because the partial run in `runs/mobilenet_v2/qlstm_h16_s2` has no summary.json yet.
- `results/mobilenet_v2/` has the interim report with 2 QLSTM seeds.
- To resume: `.\resume.ps1 -Threads 2`, or `-Threads 1` to run cooler.

## Earlier stop (2026-12-05)
- MobileNetV2 extraction is complete: 1203/1203 videos, and only 10 of 19,248 frames had no face.
- Finished runs in `runs/mobilenet_v2/`: lstm_h16, lstm_h6 and gru_h16 for seeds 0 and 1.
- Still to run: the seed-2 baselines (~3 min), then QLSTM × 3 seeds (~2.5 h). `.\resume.ps1 -Threads 2` picks up exactly there.
- An interim report from the 6 finished runs is in `results/mobilenet_v2/`.

## Status
- **Backbone switched to MobileNetV2** at the user's request (frozen, 1280-d per frame). The QLSTM vs LSTM/GRU comparison is unchanged.
- MobileNetV2 features go to `cache/celebdf_mobilenet_v2/`. They use the same `splits.json` as before: train 852, val 251, test 100 (official list).
- Extraction runs at about 3.1 s per video on 2 threads. When it finishes, `run_all.sh` trains the baselines and QLSTM × 3 seeds, then writes `results/mobilenet_v2/`.
- The old ResNet50 features are kept, paused at 623 / 1203, in `cache/celebdf/`. `.\resume.ps1 -Backbone resnet50` finishes them if a backbone comparison is wanted later.
- Environment: WSL2 Ubuntu-24.04 (root), venv `/root/qlstm-venv`. D: is a removable drive mounted at `/mnt/d`.

## Resume after an interruption (PowerShell, in d:\project)
```powershell
.\resume.ps1 -Threads 2                       # MobileNetV2 (default)
.\resume.ps1 -Threads 2 -Backbone resnet50    # finish the ResNet50 comparison
```
If scripts are blocked, use `powershell -ExecutionPolicy Bypass -File .\resume.ps1 -Threads 2`. Cached videos and finished runs are skipped.

## Backup
A copy is kept at `C:\Users\Mergin Reja Martin\qlstm_backup`; Claude refreshes it at milestones. To refresh it by hand:
`robocopy d:\project "$env:USERPROFILE\qlstm_backup" /E /XD .venv .tools data /XF *.tmp`

## Housekeeping
- Sleep on AC power is disabled. To restore it: `powercfg /change standby-timeout-ac 10`.
- `.venv\` (the Windows venv blocked by Smart App Control) can be deleted.
