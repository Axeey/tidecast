$ErrorActionPreference = 'Continue'
$AppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $AppDir

Write-Host '[tidecast.] Checking Python 3.10+...' -ForegroundColor Cyan

function Find-WorkingPython {
    $check = 'import sys, tkinter; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'
    $candidates = @(
        @{ Exe = 'py'; Args = @('-3') },
        @{ Exe = 'python'; Args = @() }
    )
    foreach ($v in @('315', '314', '313', '312', '311', '310')) {
        if ($env:LOCALAPPDATA) {
            $p1 = Join-Path $env:LOCALAPPDATA ("Programs\Python\Python$v\python.exe")
            if (Test-Path -LiteralPath $p1) { $candidates += @{ Exe = $p1; Args = @() } }
        }
        if ($env:ProgramFiles) {
            $p2 = Join-Path $env:ProgramFiles ("Python$v\python.exe")
            if (Test-Path -LiteralPath $p2) { $candidates += @{ Exe = $p2; Args = @() } }
        }
    }
    foreach ($c in $candidates) {
        try {
            $cmd = Get-Command $c.Exe -ErrorAction SilentlyContinue
            if (-not $cmd -and -not (Test-Path -LiteralPath $c.Exe)) { continue }
            $allArgs = @($c.Args) + @('-c', $check)
            $global:LASTEXITCODE = 1
            & $c.Exe @allArgs *> $null
            if ($LASTEXITCODE -eq 0) {
                return $c
            }
        } catch {}
    }
    return $null
}

$py = Find-WorkingPython
if (-not $py) {
    Write-Host '[tidecast.] Python 3.10+ not found. Downloading official Python 3.12 installer...' -ForegroundColor Yellow
    $setupExe = Join-Path $env:TEMP 'tidecast-python-3.12.8-amd64.exe'
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile $setupExe
    } catch {
        Write-Host ('[ERROR] Could not download Python 3.12: ' + $_.Exception.Message) -ForegroundColor Red
        exit 1
    }
    Write-Host '[tidecast.] Installing Python 3.12 silently (takes ~20 seconds, first time only)...' -ForegroundColor Yellow
    Start-Process -FilePath $setupExe -ArgumentList '/quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_tcltk=1 Include_pip=1' -Wait
    Remove-Item -Force -ErrorAction SilentlyContinue $setupExe
    $py = Find-WorkingPython
    if (-not $py) {
        Write-Host '[ERROR] Python 3.12 could not be detected after install. Please install Python 3.12 from https://www.python.org/downloads/ and check Add python.exe to PATH.' -ForegroundColor Red
        exit 1
    }
}

Write-Host ('[tidecast.] Using Python: ' + $py.Exe) -ForegroundColor Cyan

$venvDir = Join-Path $AppDir '.venv'
$venvPy = Join-Path $venvDir 'Scripts\python.exe'
$depsMarker = Join-Path $venvDir '.deps_ready_v2'

if (-not (Test-Path -LiteralPath $venvPy)) {
    Write-Host '[tidecast.] Creating virtual environment (first run only)...' -ForegroundColor Cyan
    $venvArgs = @($py.Args) + @('-m', 'venv', $venvDir)
    & $py.Exe @venvArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[ERROR] Failed to create virtual environment.' -ForegroundColor Red
        exit 1
    }
}

if (-not (Test-Path -LiteralPath $depsMarker)) {
    Write-Host '[tidecast.] Installing packages (customtkinter, mss, numpy, pynput, Pillow)...' -ForegroundColor Cyan
    & $venvPy -m pip install --disable-pip-version-check --quiet --upgrade pip *> $null
    & $venvPy -m pip install --disable-pip-version-check -r (Join-Path $AppDir 'requirements.txt')
    if ($LASTEXITCODE -ne 0) {
        Write-Host '[ERROR] Package installation failed. Check your internet connection.' -ForegroundColor Red
        exit 1
    }
    Set-Content -LiteralPath $depsMarker -Value 'ok'
}

Write-Host '[tidecast.] Opening tidecast. now!' -ForegroundColor Green
& $venvPy (Join-Path $AppDir 'main.py')
exit $LASTEXITCODE
