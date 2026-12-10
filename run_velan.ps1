[CmdletBinding(PositionalBinding = $false)]
param(
    [ValidateSet("voice", "text", "ui")]
    [Alias("InputMode", "InputType")]
    [string]$Mode = "voice",
    [switch]$Voice,
    [switch]$Text,
    [switch]$UI,
    [switch]$NoWakeWord,
    [switch]$NoSpeakerVerify,
    [switch]$NoTTS,
    [string]$Thread = "velan-main",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

if ((@($Voice, $Text, $UI) | Where-Object { $_ }).Count -gt 1) {
    throw "Cannot specify more than one of -Voice, -Text, and -UI at the same time."
}

$SelectedMode = $Mode
$ModeExplicit = $PSBoundParameters.ContainsKey("Mode")

if ($Voice) {
    if ($ModeExplicit -and $Mode -ne "voice") {
        throw "Conflicting arguments: -Mode '$Mode' and -Voice cannot be combined."
    }
    $SelectedMode = "voice"
} elseif ($Text) {
    if ($ModeExplicit -and $Mode -ne "text") {
        throw "Conflicting arguments: -Mode '$Mode' and -Text cannot be combined."
    }
    $SelectedMode = "text"
} elseif ($UI) {
    if ($ModeExplicit -and $Mode -ne "ui") {
        throw "Conflicting arguments: -Mode '$Mode' and -UI cannot be combined."
    }
    $SelectedMode = "ui"
}

$ForwardedArgs = @()
if ($ExtraArgs) {
    $skipNext = $false
    for ($i = 0; $i -lt $ExtraArgs.Count; $i++) {
        if ($skipNext) {
            $skipNext = $false
            continue
        }
        $arg = $ExtraArgs[$i]
        $lower = $arg.ToLowerInvariant()
        if ($lower -in @("voice", "--voice")) {
            $SelectedMode = "voice"
            continue
        }
        if ($lower -in @("text", "--text")) {
            $SelectedMode = "text"
            continue
        }
        if ($lower -in @("ui", "--ui")) {
            $SelectedMode = "ui"
            continue
        }
        if ($lower -eq "--mode" -and ($i + 1) -lt $ExtraArgs.Count) {
            $nextMode = $ExtraArgs[$i + 1].ToLowerInvariant()
            if ($nextMode -notin @("voice", "text", "ui")) {
                throw "Invalid --mode value '$($ExtraArgs[$i + 1])'. Expected 'voice', 'text', or 'ui'."
            }
            $SelectedMode = $nextMode
            $skipNext = $true
            continue
        }
        $ForwardedArgs += $arg
    }
}

$PythonExe = "C:\Users\1pran\AppData\Local\Programs\Python\Python312\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

$ArgsList = @("-m", "velan.main", "--mode", $SelectedMode, "--thread", $Thread)
if ($NoWakeWord) { $ArgsList += "--no-wake-word" }
if ($NoSpeakerVerify) { $ArgsList += "--no-speaker-verify" }
if ($NoTTS) { $ArgsList += "--no-tts" }
if ($ForwardedArgs.Count -gt 0) { $ArgsList += $ForwardedArgs }

Push-Location $PSScriptRoot
try {
    & $PythonExe @ArgsList
} finally {
    Pop-Location
}
