# Improvement experiments E1-E4 (resumable). Waits until run_plan.ps1 has finished. Log: outputs\logs\experiments.log
Set-Location $PSScriptRoot\..
$py = ".\.venv\Scripts\python.exe"
$log = "outputs\logs\experiments.log"
New-Item -ItemType Directory -Force outputs\logs | Out-Null
while (-not (Select-String -Quiet -Path outputs\logs\plan.log -Pattern "PLAN DONE" -ErrorAction SilentlyContinue)) {
  "waiting for run_plan.ps1 to finish ... $(Get-Date -Format 'HH:mm')" | Tee-Object -Append $log; Start-Sleep 600
}
function Run($name, [string[]]$a) {
  "===== $name  start $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
  & $py scripts\run_sweep.py --datasets irony emotion --models BERTweet RoBERTa --seeds 0 1 2 3 4 --variants inceptive @a 2>&1 | Tee-Object -Append $log
  "===== $name  end   $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
}
Run "E1 masked mean pooling"     @('--pool','masked')
Run "E2 head learning rate 1e-3" @('--head_lr','1e-3')
Run "E3 authors' code version"   @('--official')
Run "E4 [CLS] + masked pooling"  @('--pool','cls_masked')
"===== EXPERIMENTS DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
