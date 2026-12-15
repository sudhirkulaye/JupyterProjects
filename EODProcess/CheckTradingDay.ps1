# Tells whether a date was an NSE/BSE trading day, using NseBseHolidays.txt.
# Usage:  powershell -ExecutionPolicy Bypass -File CheckTradingDay.ps1 -Date 2026-12-25
# Prints TRADING DAY / HOLIDAY / WEEKEND / UNKNOWN YEAR. Exit code: 0 trading day, 2 holiday/weekend,
# 3 the year is not in the list yet (then rely on the bhavcopy 404 check and refresh the list).
param([Parameter(Mandatory = $true)][datetime]$Date)
$d = $Date.ToString('yyyy-MM-dd')
if ($Date.DayOfWeek -in 'Saturday','Sunday') { Write-Host "WEEKEND $d ($($Date.DayOfWeek))"; exit 2 }
$lines = Get-Content (Join-Path $PSScriptRoot 'NseBseHolidays.txt') | Where-Object { $_ -match '^\d{4}-\d{2}-\d{2}' }
$hit = $lines | Where-Object { $_.StartsWith($d) } | Select-Object -First 1
if ($hit) { Write-Host "HOLIDAY $hit"; exit 2 }
if (-not ($lines | Where-Object { $_.StartsWith("$($Date.Year)-") })) {
    Write-Host "UNKNOWN YEAR $($Date.Year): not in NseBseHolidays.txt (refresh it from NSE)"; exit 3 }
Write-Host "TRADING DAY $d"; exit 0
