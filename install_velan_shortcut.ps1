param(
    [switch]$NoWakeWord,
    [switch]$NoSpeakerVerify
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = "C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe"

if (-not (Test-Path $PythonExe)) {
    throw "python.exe not found at $PythonExe"
}

$Flags = @("no_wake_word=" + ($(if ($NoWakeWord) { "True" } else { "False" })))
$Flags += ("no_speaker_verify=" + ($(if ($NoSpeakerVerify) { "True" } else { "False" })))
$PyCall = "from velan.ui.desktop_app import install_shortcuts; paths = install_shortcuts(" + ($Flags -join ", ") + "); [print('Shortcut ready:', p) for p in paths]"

Write-Host "Installing Velan AI shortcuts with matching Taskbar AppUserModelID..." -ForegroundColor Cyan
& $PythonExe -c $PyCall

Write-Host ""
Write-Host "Done! If you already pinned an older icon before this update:" -ForegroundColor Yellow
Write-Host "  1. Right-click the old taskbar icon -> Unpin from taskbar" -ForegroundColor Yellow
Write-Host "  2. Right-click 'Velan AI' on Desktop -> Show more options -> Pin to taskbar" -ForegroundColor Yellow
