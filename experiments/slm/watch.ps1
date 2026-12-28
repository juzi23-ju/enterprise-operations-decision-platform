param([int]$TrainingId,[string]$Folder)
$ErrorActionPreference = 'Stop'
$parentId = (Get-CimInstance Win32_Process -Filter "ProcessId=$PID").ParentProcessId
if ($TrainingId -ne $parentId) {throw 'Can only supervise the parent trainer'}
$target = Get-Process -Id $TrainingId
$start = $target.StartTime
$lastAlert = Get-Date
while (!$target.HasExited) {
    $gpu = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory)
    if (!$gpu.Count) {throw 'GPU counters unavailable'}
    $own = @($gpu | Where-Object Name -Like "pid_${TrainingId}_*")
    $shared = [long](($own | Measure-Object -Property SharedUsage -Sum).Sum)
    $dedicated = [long](($own | Measure-Object -Property DedicatedUsage -Sum).Sum)
    $battery = Get-CimInstance Win32_Battery
    if (!$battery) {throw 'No power status'}
    $used = [int](& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $used -lt 1) {throw 'GPU unavailable'}
    $now = Get-Date
    $progress = Get-Item -LiteralPath "$Folder/steps.jsonl"
    $stall = ($now - $progress.LastWriteTime).TotalSeconds
    $reason = ''
    if ($shared -gt 500MB) {$reason = 'shared_limit'}
    elseif ($battery.BatteryStatus -eq 1 -and $battery.EstimatedChargeRemaining -le 30) {$reason = 'low_battery'}
    elseif ($battery.BatteryStatus -eq 1) {$reason = 'unplugged'}
    elseif ($used -ge 7168) {$reason = 'vram_limit'}
    elseif ($stall -ge 600 -and ($now - $lastAlert).TotalSeconds -ge 600) {
        $reason = 'stall_warning'
        $lastAlert = $now
        Write-Warning "No step in 10 minutes for $TrainingId"
    }
    $sample = [ordered]@{time=$now.ToString('o'); pid=$TrainingId; battery=$battery.EstimatedChargeRemaining; power=$battery.BatteryStatus; gpu_mib=$used; shared_bytes=$shared; dedicated_bytes=$dedicated; stall_s=[int]$stall; reason=$reason}
    $sample | ConvertTo-Json -Compress | Add-Content -LiteralPath "$Folder/watch.jsonl" -Encoding utf8
    if ($reason -in 'shared_limit','low_battery') {
        if (!$target.HasExited -and $target.StartTime -eq $start) {$target.Kill()}
        break
    }
    if ($reason -in 'unplugged','vram_limit') {break}
    Start-Sleep -Seconds 3
}
