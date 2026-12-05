[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("voice", "text")]
    [string]$Mode = "voice",
    [switch]$NoWakeWord,
    [switch]$NoSpeakerVerify,
    [switch]$NoTTS,
    [string]$Thread = "velan-main",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$PythonExe = "C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe"

if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$ArgsList = @("-m", "velan.main", "--mode", $Mode, "--thread", $Thread)
if ($NoWakeWord) { $ArgsList += "--no-wake-word" }
if ($NoSpeakerVerify) { $ArgsList += "--no-speaker-verify" }
if ($NoTTS) { $ArgsList += "--no-tts" }
if ($ExtraArgs) { $ArgsList += $ExtraArgs }

Push-Location $PSScriptRoot
try {
    & $PythonExe @ArgsList
} finally {
    Pop-Location
}
