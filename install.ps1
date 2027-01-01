$ErrorActionPreference = "Stop"

$RepoUrl = "https://github.com/Alisonpinto/openbag.git"
$VenvDir = Join-Path $env:LOCALAPPDATA "openbag\venv"

function Write-Info($Message) {
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Write-Err($Message) {
    Write-Host "Error: $Message" -ForegroundColor Red
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Err "git is required to install OpenBag from GitHub."
    Write-Host "Install Git via: winget install Git.Git"
    exit 1
}

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Write-Info "Detected uv — installing OpenBag in an isolated uv tool environment..."
    uv tool install --force --python ">=3.10" "git+$RepoUrl"
    if ($LASTEXITCODE -ne 0) {
        Write-Err "uv failed to install OpenBag."
        Write-Host "Troubleshooting:"
        Write-Host "  • Ensure Python 3.10+ is available or run: uv python install 3.12"
        Write-Host "  • Check network/git access or reset with: uv tool uninstall openbag"
        exit 1
    }
    if (-not (Get-Command openbag -ErrorAction SilentlyContinue)) {
        Write-Warning "openbag is not yet on your PATH. Run 'uv tool update-shell' and restart your terminal."
    }
} else {
    $PythonCmd = $null
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $PythonCmd = "python"
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $PythonCmd = "py"
    }

    if (-not $PythonCmd) {
        Write-Err "Python 3.10+ is not installed or not on PATH."
        Write-Host "Install Python 3.10+ via: winget install Python.Python.3.12"
        exit 1
    }

    $VersionCheckArgs = if ($PythonCmd -eq "py") {
        @("-3", "-c", "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)")
    } else {
        @("-c", "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)")
    }
    & $PythonCmd @VersionCheckArgs
    if ($LASTEXITCODE -ne 0) {
        Write-Err "Python 3.10 or higher is required."
        Write-Host "Install Python 3.12 via: winget install Python.Python.3.12"
        exit 1
    }

    if (Get-Command pipx -ErrorAction SilentlyContinue) {
        Write-Info "Detected pipx — installing OpenBag via pipx..."
        pipx install --force "git+$RepoUrl"
        if ($LASTEXITCODE -ne 0) {
            Write-Err "pipx failed to install OpenBag. Check your network connection or reset with: pipx uninstall openbag"
            exit 1
        }
        if (-not (Get-Command openbag -ErrorAction SilentlyContinue)) {
            Write-Warning "openbag is not yet on your PATH. Run 'pipx ensurepath' and restart your terminal."
        }
    } else {
        Write-Info "Creating isolated virtual environment at $VenvDir..."
        $ParentDir = Split-Path -Parent $VenvDir
        if (-not (Test-Path $ParentDir)) {
            New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null
        }

        if ($PythonCmd -eq "py") {
            & py -3 -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Failed to create virtual environment at $VenvDir."
            exit 1
        }

        $PipExe = Join-Path $VenvDir "Scripts\pip.exe"
        $ScriptsDir = Join-Path $VenvDir "Scripts"

        Write-Info "Installing OpenBag into isolated venv (system Python will not be modified)..."
        & $PipExe install --upgrade pip | Out-Null
        & $PipExe install --upgrade "git+$RepoUrl"
        if ($LASTEXITCODE -ne 0) {
            Write-Err "Dependency installation failed."
            Write-Host "Troubleshooting:"
            Write-Host "  • Verify Python 3.10+ and network/git connectivity."
            Write-Host "  • To reset cleanly: Remove-Item -Recurse -Force `"$VenvDir`""
            exit 1
        }

        $PathEntries = ($env:PATH -split ";") | ForEach-Object { $_.TrimEnd("\") }
        if ($PathEntries -notcontains $ScriptsDir.TrimEnd("\")) {
            Write-Warning "$ScriptsDir is not in your PATH."
            Write-Host "Add it to your current PowerShell session with:"
            Write-Host "  `$env:PATH = `"$ScriptsDir;`$env:PATH`""
            Write-Host "Or permanently for your user account with:"
            Write-Host "  [Environment]::SetEnvironmentVariable(`"Path`", `"`$env:Path;$ScriptsDir`", `"User`")"
        }
    }
}

Write-Info "OpenBag installed successfully!"
Write-Host "Verify your installation:"
Write-Host "  openbag --help"
Write-Host "  openbag setup"
