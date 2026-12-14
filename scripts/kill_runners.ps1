$procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {$_.CommandLine -like '*night_runner*'}
foreach ($p in $procs) {
  Write-Output ("killing PID " + $p.ProcessId + " : " + $p.CommandLine)
  Stop-Process -Id $p.ProcessId -Force
}
if (-not $procs) { Write-Output "no runner processes found" }
