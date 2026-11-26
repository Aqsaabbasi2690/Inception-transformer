# Remaining main experiments (resumable: finished runs are skipped). Log: outputs\logs\plan.log
Set-Location $PSScriptRoot\..
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force outputs\logs | Out-Null
function Run($phase, [string[]]$a) {
  "===== $phase  start $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append outputs\logs\plan.log
  & $py scripts\run_sweep.py @a 2>&1 | Tee-Object -Append outputs\logs\plan.log
  "===== $phase  end   $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append outputs\logs\plan.log
}
Run "A caves RoBERTa 10 seeds"  @('--datasets','caves','--models','RoBERTa')
Run "B caves CT-BERT 3 seeds"   @('--datasets','caves','--models','CT-BERT','--seeds','0','1','2','--amp')
Run "C ohsumed BioBERT 5 seeds" @('--datasets','ohsumed','--models','BioBERT','--seeds','0','1','2','3','4','--amp')
Run "D bangla XLM-R 3 seeds"    @('--datasets','bangla','--models','XLM-R','--seeds','0','1','2','--amp')
"===== PLAN DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append outputs\logs\plan.log
