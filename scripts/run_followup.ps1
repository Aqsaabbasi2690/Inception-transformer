# Follow-up: confirm E1 (masked mean pooling) with more seeds and on CAVES/OHSUMED. Log: outputs\logs\followup.log
Set-Location $PSScriptRoot\..
$py = ".\.venv\Scripts\python.exe"
$log = "outputs\logs\followup.log"
function Run($name, [string[]]$a) {
  "===== $name  start $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
  & $py scripts\run_sweep.py --variants inceptive --pool masked @a 2>&1 | Tee-Object -Append $log
  "===== $name  end   $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
}
Run "F1 E1 BERTweet seeds 5-9"  @('--datasets','irony','emotion','--models','BERTweet','--seeds','5','6','7','8','9')
Run "F2 E1 CAVES RoBERTa"       @('--datasets','caves','--models','RoBERTa')
Run "F3 E1 OHSUMED BioBERT"     @('--datasets','ohsumed','--models','BioBERT','--seeds','0','1','2','3','4','--amp')
"===== FOLLOWUP DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Tee-Object -Append $log
