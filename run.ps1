$Port = 8000
$Ip = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
    $_.InterfaceAlias -notmatch "Loopback" -and $_.IPAddress -notlike "169.254.*"
} | Select-Object -First 1 -ExpandProperty IPAddress)

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " FlashNotes Server Starting" -ForegroundColor Cyan
Write-Host " PC    : http://127.0.0.1:$Port" -ForegroundColor Green
if ($Ip) {
    Write-Host " iPad  : http://${Ip}:$Port" -ForegroundColor Yellow
}
Write-Host "========================================" -ForegroundColor Cyan

uv run uvicorn app.main:app --host 0.0.0.0 --port $Port
