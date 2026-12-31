# Resume the full experiment (extraction -> baselines -> QLSTM -> report).
# Already-extracted videos and finished training runs are skipped automatically.
#   .\resume.ps1                         -> MobileNetV2 backbone, 4 threads
#   .\resume.ps1 -Threads 2              -> cooler, ~1.5x slower
#   .\resume.ps1 -Backbone resnet50      -> the original ResNet50 pipeline
param([int]$Threads = 0, [string]$Backbone = "mobilenet_v2")
$cmd = "export QLSTM_THREADS=$Threads BACKBONE=$Backbone; sed 's/\r$//' run_all.sh > /root/run_all.sh && bash /root/run_all.sh /mnt/d/project >> logs/run_all.log 2>&1"
Write-Host "Running $Backbone pipeline in WSL (log: d:\project\logs\run_all.log). Keep this window open; Ctrl+C stops it safely."
wsl -d Ubuntu-24.04 -u root --cd /mnt/d/project -- bash -c $cmd
Get-Content "$PSScriptRoot\logs\run_all.log" -Tail 25
