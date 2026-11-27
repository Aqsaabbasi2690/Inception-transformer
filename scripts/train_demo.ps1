# Trains the 4 demo models for app/app.py (seed 100, checkpoints saved). Log: outputs\logs\demo_train.log
# Their result files are moved to outputs\demo so they never mix with the report's results.
Set-Location $PSScriptRoot\..
$py = ".\.venv\Scripts\python.exe"
$log = "outputs\logs\demo_train.log"
$jobs = @(
  @('--dataset', 'irony',   '--model', 'BERTweet', '--variant', 'baseline'),
  @('--dataset', 'irony',   '--model', 'BERTweet', '--variant', 'inceptive', '--pool', 'masked'),
  @('--dataset', 'emotion', '--model', 'BERTweet', '--variant', 'baseline'),
  @('--dataset', 'emotion', '--model', 'BERTweet', '--variant', 'inceptive', '--pool', 'masked')
)
foreach ($j in $jobs) {
  "===== $($j -join ' ')  start $(Get-Date -Format 'HH:mm')" | Tee-Object -Append $log
  & $py -m src.train @j --seed 100 --save_ckpt 2>&1 | ForEach-Object { "$_" } | Select-String "FINAL|Error|Traceback" | ForEach-Object { "$_" } | Tee-Object -Append $log
}
New-Item -ItemType Directory -Force outputs\demo | Out-Null
Get-ChildItem outputs\results -Recurse -Filter *_seed100.json | Move-Item -Destination outputs\demo -Force
"===== checkpoints:" | Tee-Object -Append $log
Get-ChildItem outputs\checkpoints -Recurse -Filter *_seed100.pt | ForEach-Object { "  " + $_.Directory.Name + "\" + $_.Name } | Tee-Object -Append $log
"===== DEMO MODELS DONE $(Get-Date -Format 'HH:mm')" | Tee-Object -Append $log
