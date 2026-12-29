<#
.SYNOPSIS
    Install the SAM 3 GIMP plug-in on Windows, and optionally pre-build the
    sam3gimpd daemon environment.

.DESCRIPTION
    The plug-in half is pure Python and installs by copying one directory into
    GIMP's user plug-ins folder -- GIMP requires <plug-ins>\sam3_gimp\sam3_gimp.py,
    the directory and the entry file sharing a name.

    The daemon half (torch, transformers, ~3 GB) lives in its own virtualenv
    under %LOCALAPPDATA%\sam3-gimp\venv and is normally built by the plug-in's
    own Setup dialog on first run. -SetupVenv does the same thing here, for
    people who would rather watch a console than a progress bar, and for
    unattended installs.

    Nothing in this script needs administrator rights: every path it writes to
    is user-scoped.

.PARAMETER PluginDir
    GIMP's user plug-ins directory. Default: $env:GIMP3_PLUGIN_DIR if set,
    otherwise $env:APPDATA\GIMP\<GimpVersion>\plug-ins.

.PARAMETER GimpVersion
    GIMP major.minor whose configuration directory to target. Default: the
    newest 3.x directory under %APPDATA%\GIMP that exists, else 3.0.

.PARAMETER Source
    The repository's plugin\sam3_gimp directory. Default: resolved relative to
    this script, so a checkout just works.

.PARAMETER SetupVenv
    Also create %LOCALAPPDATA%\sam3-gimp\venv and install the sam3gimpd package into
    it. Uses uv when available (much faster, and it can fetch its own Python),
    otherwise falls back to the py launcher / python on PATH. A uv this script
    downloads is checked against a pinned SHA-256 before it is run.

.PARAMETER Torch
    With -SetupVenv, also install torch and transformers into the venv, the
    same two steps the Setup dialog takes: the pinned torch and torchvision
    from the PyTorch index alone, then the daemon's [runtime] extra
    (transformers and friends, no torch) from PyPI. Without it the venv can
    still serve --stub mode, which is enough to prove the whole pipeline works
    before committing to a 2 GB download.

.PARAMETER Accelerator
    Which torch flavour -Torch installs: 'cuda' (default; NVIDIA, CUDA 13.0
    wheels, which need driver 580 or newer) or 'cpu'. Setup's GUI detects this
    itself; here you say.

.PARAMETER CudaIndex
    PyTorch wheel index used by -Torch -Accelerator cuda. Default is the cu130
    channel, or cu126 for a GPU older than the CUDA 13.0 wheels support (compute
    capability below 7.5, such as the GTX 10 series; needs driver 528.33 or
    newer). The cpu flavour always uses the /whl/cpu channel.

.PARAMETER PythonVersion
    Interpreter version uv provisions for the venv. Default 3.11, the same pin
    the Setup dialog uses (bootstrap.PINNED_PYTHON).

.PARAMETER Clean
    Delete the target sam3_gimp directory before copying, rather than merging
    into it. Use after renaming or removing plug-in modules. Refused when the
    source and the target are the same directory or one is inside the other.

.PARAMETER DryRun
    Report what would happen and change nothing.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\install.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\install.ps1 -SetupVenv -Torch

.NOTES
    Written on Linux against the documented Windows layout; the GIMP paths and
    the uv bootstrap have not been executed on a Windows machine yet.
#>

[CmdletBinding()]
param(
    [string] $PluginDir,
    [string] $GimpVersion = '',
    [string] $Source,
    [switch] $SetupVenv,
    [switch] $Torch,
    [ValidateSet('cuda', 'cpu')]
    [string] $Accelerator = 'cuda',
    [string] $CudaIndex = '',
    [string] $PythonVersion = '3.11',
    [switch] $Clean,
    [switch] $DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$PluginName = 'sam3_gimp'
function Get-GimpVersion {
    <#  Newest GIMP 3.x config directory that actually exists.
        Hardcoding 3.0 wrote into the wrong folder on a 3.2 machine and the
        plug-in simply never appeared, with nothing to say why. #>
    param([string] $Requested)

    if ($Requested) { return $Requested }

    $root = Join-Path $env:APPDATA 'GIMP'
    if (Test-Path -LiteralPath $root) {
        $versions = @(Get-ChildItem -LiteralPath $root -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^3\.\d+$' } |
            Sort-Object { [version] $_.Name })
        if ($versions.Count -gt 0) { return $versions[-1].Name }
    }
    return '3.0'
}

$GimpVersion = Get-GimpVersion $GimpVersion
$AppName    = 'sam3-gimp'
$UvVersion  = '0.9.7'   # mirrors bootstrap.UV_VERSION; tests/plugin/test_entry.py checks
# SHA-256 of the uv release assets this script can download, the same values
# bootstrap.UV_SHA256 pins.  The archive is checked before uv.exe is ever run;
# no entry, or a mismatch, stops the install.
$UvSha256   = @{
    'uv-x86_64-pc-windows-msvc.zip'  = '5d250c32d3604e28dbe18dc65c668ff628c53e00dde2c642576e831e4a60da64'
    'uv-aarch64-pc-windows-msvc.zip' = '4482ad2544544e1966b6d933d38e27368ce0307739d293322c10459f698a1629'
}
# torch and torchvision as every accelerator extra in _daemon\pyproject.toml
# pins them; mirrors bootstrap.TORCH_REQUIREMENTS.
$TorchRequirements = @('torch==2.13.0', 'torchvision==0.28.0')
# The two CUDA builds and the compute capability that decides between them;
# mirrors bootstrap.torch_index_url.
$CudaIndexUrl      = 'https://download.pytorch.org/whl/cu130'
$CudaOldGpuUrl     = 'https://download.pytorch.org/whl/cu126'
$CudaMinCapability = [version] '7.5'
# Variables that would point uv or pip at another package index, a mirror or a
# configuration file; mirrors bootstrap._INDEX_OVERRIDE_VARS.  Every uv call
# passes --no-config, but uv still reads these (UV_CONFIG_FILE even overrides
# --no-config), so they are cleared while the environment is built and put
# back afterwards.  PIP_CONFIG_FILE is set to 'nul' meanwhile, which pip reads
# as "no configuration file at all".
$IndexOverrideVars = @(
    'UV_INDEX_URL', 'UV_EXTRA_INDEX_URL', 'UV_INDEX', 'UV_DEFAULT_INDEX',
    'UV_INDEX_STRATEGY', 'UV_FIND_LINKS', 'UV_CONFIG_FILE', 'UV_TORCH_BACKEND',
    'UV_OVERRIDE', 'UV_CONSTRAINT', 'UV_BUILD_CONSTRAINT',
    'UV_PYTHON_INSTALL_MIRROR', 'UV_PYPY_INSTALL_MIRROR', 'UV_PYTHON_DOWNLOADS_JSON_URL',
    'PIP_INDEX_URL', 'PIP_EXTRA_INDEX_URL', 'PIP_FIND_LINKS', 'PIP_CONSTRAINT',
    'PIP_CONFIG_FILE'
)
$SkipDirs   = @('__pycache__', '.git', '.mypy_cache', '.pytest_cache', '.ruff_cache')
$SkipExt    = @('.pyc', '.pyo', '.orig', '.rej', '.swp')

# --------------------------------------------------------------------------- #
# output helpers
# --------------------------------------------------------------------------- #
function Write-Step  { param([string] $Message) Write-Host "==> $Message" -ForegroundColor Cyan }
function Write-Ok    { param([string] $Message) Write-Host "    $Message" -ForegroundColor Green }
function Write-Info  { param([string] $Message) Write-Host "    $Message" }
function Write-Warn2 { param([string] $Message) Write-Host "    $Message" -ForegroundColor Yellow }

function Fail {
    param([string] $Message, [string] $Hint)
    Write-Host ''
    Write-Host "ERROR: $Message" -ForegroundColor Red
    if ($Hint) { Write-Host "       $Hint" -ForegroundColor Yellow }
    exit 1
}

# --------------------------------------------------------------------------- #
# path resolution
# --------------------------------------------------------------------------- #
function Get-SourceDir {
    param([string] $Explicit, [string] $ScriptDir)

    if ($Explicit) {
        if (-not (Test-Path -LiteralPath $Explicit)) {
            Fail "The -Source directory does not exist: $Explicit"
        }
        return (Resolve-Path -LiteralPath $Explicit).Path
    }

    # tools\install.ps1  ->  ..\plugin\sam3_gimp
    $candidate = Join-Path (Split-Path -Parent $ScriptDir) "plugin\$PluginName"
    if (Test-Path -LiteralPath $candidate) {
        return (Resolve-Path -LiteralPath $candidate).Path
    }

    # A flattened release layout: install.ps1 next to the plug-in directory.
    $candidate = Join-Path $ScriptDir $PluginName
    if (Test-Path -LiteralPath $candidate) {
        return (Resolve-Path -LiteralPath $candidate).Path
    }

    Fail "Could not find the plug-in source directory." `
         "Pass -Source <path to plugin\$PluginName>."
}

function Get-GimpPluginDir {
    param([string] $Explicit, [string] $Version)

    if ($Explicit)                 { return [System.Environment]::ExpandEnvironmentVariables($Explicit) }
    if ($env:GIMP3_PLUGIN_DIR)     { return $env:GIMP3_PLUGIN_DIR }
    if ($env:GIMP_PLUGIN_DIR)      { return $env:GIMP_PLUGIN_DIR }

    $roaming = $env:APPDATA
    if (-not $roaming) { $roaming = Join-Path $env:USERPROFILE 'AppData\Roaming' }
    return Join-Path $roaming "GIMP\$Version\plug-ins"
}

function Get-AppBaseDir {
    $local = $env:LOCALAPPDATA
    if (-not $local) { $local = Join-Path $env:USERPROFILE 'AppData\Local' }
    return Join-Path $local $AppName
}

# --------------------------------------------------------------------------- #
# copying
# --------------------------------------------------------------------------- #
function Get-PluginFiles {
    param([string] $Root)

    Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object {
        $relative = $_.FullName.Substring($Root.Length).TrimStart('\')
        $parts    = $relative.Split('\')
        $inSkipped = $false
        foreach ($part in $parts[0..([Math]::Max(0, $parts.Length - 2))]) {
            if ($SkipDirs -contains $part) { $inSkipped = $true }
        }
        (-not $inSkipped) -and ($SkipExt -notcontains $_.Extension) -and (-not $_.Name.EndsWith('~'))
    }
}


function Install-Plugin {
    param([string] $SourceDir, [string] $TargetRoot, [switch] $CleanFirst, [switch] $Simulate)

    $entry = Join-Path $SourceDir "$PluginName.py"
    if (-not (Test-Path -LiteralPath $entry)) {
        Fail "$SourceDir does not contain $PluginName.py." `
             "GIMP requires the entry file to be named after its directory."
    }

    $target = Join-Path $TargetRoot $PluginName

    if ($CleanFirst -and (Test-Path -LiteralPath $target)) {
        # Removing the target would remove the source with it.
        $paths = $ExecutionContext.SessionState.Path
        $from  = $paths.GetUnresolvedProviderPathFromPSPath($SourceDir).TrimEnd('\') + '\'
        $to    = $paths.GetUnresolvedProviderPathFromPSPath($target).TrimEnd('\') + '\'
        $ignoreCase = [System.StringComparison]::OrdinalIgnoreCase
        if ($from.StartsWith($to, $ignoreCase) -or $to.StartsWith($from, $ignoreCase)) {
            Fail "-Clean would delete the plug-in source: $SourceDir overlaps $target." `
                 "Run this script from a copy outside the plug-ins directory, or leave out -Clean."
        }
        Write-Info "removing existing $target"
        if (-not $Simulate) { Remove-Item -LiteralPath $target -Recurse -Force }
    }

    if (-not (Test-Path -LiteralPath $TargetRoot)) {
        Write-Warn2 "$TargetRoot does not exist yet - creating it."
        Write-Warn2 "If GIMP $GimpVersion is installed but has never been run, that is expected."
        if (-not $Simulate) { New-Item -ItemType Directory -Path $TargetRoot -Force | Out-Null }
    }

    # The daemon ships inside the plug-in directory (sam3_gimp\_daemon), so the
    # ordinary file walk already includes it -- there is nothing to overlay.
    $items = New-Object System.Collections.ArrayList
    foreach ($f in @(Get-PluginFiles -Root $SourceDir)) {
        [void] $items.Add([pscustomobject]@{
            Full = $f.FullName
            Rel  = $f.FullName.Substring($SourceDir.Length).TrimStart('\')
        })
    }

    if (-not (Test-Path -LiteralPath (Join-Path $SourceDir '_daemon\pyproject.toml'))) {
        Write-Warn2 "_daemon\ is missing from the plug-in source."
        Write-Warn2 "Setup will not be able to install the daemon without it."
    }

    $copied  = 0
    $skipped = 0

    foreach ($file in $items) {
        $relative = $file.Rel
        $dest     = Join-Path $target $relative

        $same = $false
        if (Test-Path -LiteralPath $dest) {
            $sourceHash = (Get-FileHash -LiteralPath $file.Full -Algorithm SHA256).Hash
            $destHash   = (Get-FileHash -LiteralPath $dest        -Algorithm SHA256).Hash
            $same = ($sourceHash -eq $destHash)
        }

        if ($same) {
            $skipped++
            continue
        }

        Write-Info "+ $relative"
        if (-not $Simulate) {
            $parent = Split-Path -Parent $dest
            if (-not (Test-Path -LiteralPath $parent)) {
                New-Item -ItemType Directory -Path $parent -Force | Out-Null
            }
            Copy-Item -LiteralPath $file.Full -Destination $dest -Force
        }
        $copied++
    }

    Write-Ok "$copied file(s) written, $skipped unchanged"
    return $target
}

# --------------------------------------------------------------------------- #
# the daemon environment
# --------------------------------------------------------------------------- #
function Find-Uv {
    param([string] $BaseDir)

    $bundled = Join-Path $BaseDir 'tools\uv.exe'
    if (Test-Path -LiteralPath $bundled) {
        # Only a uv of the pinned version, as the Setup dialog decides
        # (bootstrap.installed_uv_version): the version is recorded when uv is
        # fetched, and a uv from before the record existed is 0.9.7.
        $record  = Join-Path $BaseDir 'tools\uv-version.txt'
        $version = '0.9.7'
        if (Test-Path -LiteralPath $record) {
            $text = Get-Content -LiteralPath $record -Raw
            if ($text) { $version = $text.Trim() } else { $version = '' }
        }
        if ($version -eq $UvVersion) { return $bundled }
        Write-Info "the uv in $BaseDir\tools is $version, not $UvVersion; replacing it"
        return $null
    }

    $onPath = Get-Command uv -ErrorAction SilentlyContinue
    if ($onPath) { return $onPath.Source }

    return $null
}

function Install-Uv {
    <#  The pinned release asset, the same one the Setup dialog downloads
        (bootstrap.UV_VERSION), so the two install routes cannot drift.  The
        astral.sh installer script fetches whatever is newest.  The archive is
        checked against $UvSha256 -- pinned here, not fetched from the release
        it is meant to vouch for -- before anything in it runs. #>
    param([string] $BaseDir, [switch] $Simulate)

    $toolsDir = Join-Path $BaseDir 'tools'
    $target   = Join-Path $toolsDir 'uv.exe'
    $arch     = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'aarch64' } else { 'x86_64' }
    $asset    = "uv-$arch-pc-windows-msvc.zip"
    $url      = "https://github.com/astral-sh/uv/releases/download/$UvVersion/$asset"
    $expected = $UvSha256[$asset]
    if (-not $expected) {
        Fail "No pinned checksum for $asset, so it will not be installed." `
             "Install uv yourself (it will be found on PATH), or let the plug-in's Setup dialog do it."
    }
    Write-Info "downloading uv $UvVersion ($asset) to $target"
    if ($Simulate) { return $target }

    if (-not (Test-Path -LiteralPath $toolsDir)) {
        New-Item -ItemType Directory -Path $toolsDir -Force | Out-Null
    }
    $staging = Join-Path ([System.IO.Path]::GetTempPath()) "sam3-gimp-uv-$UvVersion"
    $zip     = Join-Path $staging $asset
    try {
        if (Test-Path -LiteralPath $staging) { Remove-Item -LiteralPath $staging -Recurse -Force }
        New-Item -ItemType Directory -Path $staging -Force | Out-Null
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            Fail "The uv download does not match its pinned checksum (expected $expected, got $actual)." `
                 "The file was corrupted or replaced in transit; nothing was installed. Try again, or check your proxy."
        }
        Write-Info 'sha256 verified'
        Expand-Archive -LiteralPath $zip -DestinationPath $staging -Force
        $exe = Get-ChildItem -LiteralPath $staging -Recurse -File -Filter 'uv.exe' | Select-Object -First 1
        if (-not $exe) { Fail "The uv archive did not contain uv.exe: $asset" }
        # Copied under a temporary name and renamed into place, so an
        # interrupted copy never leaves a truncated uv.exe that the next run
        # would find and use.
        $partial = "$target.part"
        Copy-Item -LiteralPath $exe.FullName -Destination $partial -Force
        Move-Item -LiteralPath $partial -Destination $target -Force
        # Recorded beside it, as the Setup dialog records it, so that a later
        # pin bump replaces this uv rather than reusing it.
        [System.IO.File]::WriteAllText((Join-Path $toolsDir 'uv-version.txt'), "$UvVersion`n")
    }
    catch {
        Fail "Could not download uv $UvVersion : $($_.Exception.Message)" `
             "Fetch $url yourself, put uv.exe in $toolsDir and re-run, or let the plug-in's Setup dialog do it."
    }
    finally {
        if (Test-Path -LiteralPath $staging) {
            Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
        }
    }

    if (-not (Test-Path -LiteralPath $target)) {
        Fail "uv did not appear at $target after installation."
    }
    return $target
}

function Find-SystemPython {
    foreach ($candidate in @('py', 'python3', 'python')) {
        $command = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($command) { return $command.Source }
    }
    return $null
}

function Get-CudaIndex {
    <#  The CUDA build this GPU can run, chosen as the Setup dialog chooses it.
        With several GPUs the newest decides; without an answer from nvidia-smi
        it is the CUDA 13.0 build. #>
    $newest = $null
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        try {
            foreach ($line in @(& $smi.Source '--query-gpu=compute_cap' '--format=csv,noheader')) {
                if ("$line".Trim() -match '^\d+\.\d+$') {
                    $capability = [version] "$line".Trim()
                    if (($null -eq $newest) -or ($capability -gt $newest)) { $newest = $capability }
                }
            }
        }
        catch { Write-Warn2 "nvidia-smi did not run: $($_.Exception.Message)" }
    }
    if (($null -ne $newest) -and ($newest -lt $CudaMinCapability)) {
        Write-Info "GPU compute capability $newest is too old for CUDA 13.0; using CUDA 12.6"
        return $CudaOldGpuUrl
    }
    return $CudaIndexUrl
}

function Test-TorchMarker {
    <#  Does the venv already hold this torch build, at today's pins?
        The marker is the one the Setup dialog reads and writes
        (bootstrap.torch_marker_file), so the two routes agree about it. #>
    param([string] $Venv, [string] $Extra, [string] $Index)

    $marker = Join-Path $Venv 'sam3-gimp-torch.json'
    if (-not (Test-Path -LiteralPath $marker)) { return $false }
    try {
        $data = Get-Content -LiteralPath $marker -Raw | ConvertFrom-Json
        return ($data.extra -eq $Extra) -and ($data.index_url -eq $Index) -and
            ((@($data.requirements) -join ' ') -eq ($TorchRequirements -join ' '))
    }
    catch {
        return $false
    }
}

function Write-TorchMarker {
    param([string] $Venv, [string] $Extra, [string] $Index)

    $data = [ordered]@{
        extra        = $Extra
        index_url    = $Index
        requirements = $TorchRequirements
        installed_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    }
    # WriteAllText writes UTF-8 without a byte-order mark.
    [System.IO.File]::WriteAllText((Join-Path $Venv 'sam3-gimp-torch.json'), ($data | ConvertTo-Json))
}

function Write-DaemonMarker {
    <#  Records that the daemon went in with its [runtime] extra, the marker
        the Setup dialog checks before it skips its own daemon step
        (bootstrap.daemon_marker_file).  Written only after a [runtime]
        install: a bare one has no transformers, and Setup must not skip it. #>
    param([string] $Venv)

    $data = [ordered]@{
        extra        = 'runtime'
        installed_at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    }
    [System.IO.File]::WriteAllText((Join-Path $Venv 'sam3-gimp-daemon.json'), ($data | ConvertTo-Json))
}

function Clear-IndexOverrides {
    <#  Clears $IndexOverrideVars from this process's environment for the
        duration of the install, and returns what was there for
        Restore-IndexOverrides. #>
    $saved = @{}
    foreach ($name in $IndexOverrideVars) {
        $value = [System.Environment]::GetEnvironmentVariable($name, 'Process')
        if ($null -ne $value) {
            $saved[$name] = $value
            [System.Environment]::SetEnvironmentVariable($name, $null, 'Process')
            if ($name -ne 'PIP_CONFIG_FILE') {
                Write-Info "ignoring $name for this install; packages come only from the indexes named here"
            }
        }
    }
    # 'nul' is Python's os.devnull on Windows: pip then reads no pip.ini.
    [System.Environment]::SetEnvironmentVariable('PIP_CONFIG_FILE', 'nul', 'Process')
    return $saved
}

function Restore-IndexOverrides {
    param([hashtable] $Saved)

    [System.Environment]::SetEnvironmentVariable('PIP_CONFIG_FILE', $null, 'Process')
    if ($null -eq $Saved) { return }
    foreach ($name in @($Saved.Keys)) {
        [System.Environment]::SetEnvironmentVariable($name, $Saved[$name], 'Process')
    }
}

function New-Sam3Venv {
    param([string] $BaseDir, [string] $DaemonDir, [switch] $WithTorch, [switch] $Simulate)

    $venv       = Join-Path $BaseDir 'venv'
    $venvPython = Join-Path $venv 'Scripts\python.exe'

    if (-not (Test-Path -LiteralPath (Join-Path $DaemonDir 'pyproject.toml'))) {
        Fail "The daemon package directory was not found: $DaemonDir" `
             "It ships inside the plug-in at sam3_gimp\_daemon. Run this script from a full checkout or release zip, or skip -SetupVenv and let the Setup dialog install it."
    }

    $uv = Find-Uv -BaseDir $BaseDir
    if (-not $uv) { $uv = Install-Uv -BaseDir $BaseDir -Simulate:$Simulate }
    $haveUv = [bool] ($uv -and (Test-Path -LiteralPath $uv))
    # The package cache the Setup dialog uses too, so neither route downloads
    # torch a second time, and beside it the Python that uv downloads, so that
    # deleting $BaseDir removes everything.
    $env:UV_CACHE_DIR = Join-Path $BaseDir 'cache\uv'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $BaseDir 'python'

    if (Test-Path -LiteralPath $venvPython) {
        Write-Info "reusing existing venv at $venv"
    }
    else {
        Write-Info "creating venv at $venv (Python $PythonVersion)"
        if (-not $Simulate) {
            if ($haveUv) {
                # --python-preference managed lets uv download the interpreter
                # when the machine has none -- the same call the Setup dialog
                # makes.  --clear replaces a half-created venv, which uv
                # otherwise refuses to create over.  --no-config, on every uv
                # call here: a uv.toml or pyproject.toml in this directory, its
                # parents or %APPDATA%\uv could otherwise add an index.
                & $uv venv --no-config --clear --python $PythonVersion --python-preference managed $venv
                if ($LASTEXITCODE -ne 0) { Fail "uv venv failed (exit $LASTEXITCODE)." }
            }
            else {
                $python = Find-SystemPython
                if (-not $python) {
                    Fail "No Python found to create the venv." `
                         "Install Python 3.10+ from python.org, or let uv handle it."
                }
                & $python -m venv $venv
                if ($LASTEXITCODE -ne 0) { Fail "python -m venv failed (exit $LASTEXITCODE)." }
            }
        }
    }

    # Two steps, never one command.  torch comes from the PyTorch index alone,
    # which serves all of its dependencies; then the daemon with its [runtime]
    # extra -- transformers and the rest, no torch -- from PyPI.  One command
    # over both indexes (an extra index plus --index-strategy
    # unsafe-best-match) would let any package come from whichever index
    # offers the best version, which uv documents as open to dependency
    # confusion.
    if ($WithTorch) {
        $index = if ($Accelerator -ne 'cuda') { 'https://download.pytorch.org/whl/cpu' }
                 elseif ($CudaIndex) { $CudaIndex }
                 else { Get-CudaIndex }
        if (Test-TorchMarker -Venv $venv -Extra $Accelerator -Index $index) {
            Write-Info "torch for $Accelerator is already installed"
        }
        else {
            Write-Step "Installing torch ($Accelerator) from $index (multi-gigabyte download)"
            if (-not $Simulate) {
                # An install that fails halfway can leave no torch at all, and
                # the old marker would vouch for the one that is gone.
                $marker = Join-Path $venv 'sam3-gimp-torch.json'
                if (Test-Path -LiteralPath $marker) { Remove-Item -LiteralPath $marker -Force }
                if ($haveUv) {
                    # --reinstall-package: 2.13.0+cpu satisfies torch==2.13.0, so
                    # without it switching to CUDA would keep the CPU build.
                    & $uv pip install --python $venvPython --no-config --index-url $index `
                        --reinstall-package torch --reinstall-package torchvision @TorchRequirements
                }
                else {
                    & $venvPython -m pip install --index-url $index --force-reinstall @TorchRequirements
                }
                if ($LASTEXITCODE -ne 0) {
                    Fail "torch installation failed (exit $LASTEXITCODE)." `
                         "Check that $index has a build for Python $PythonVersion."
                }
                Write-TorchMarker -Venv $venv -Extra $Accelerator -Index $index
            }
        }
        $requirement = "$DaemonDir[runtime]"
        Write-Step 'Installing sam3gimpd[runtime]: transformers and the rest, from PyPI'
    }
    else {
        $requirement = $DaemonDir
        Write-Step "Installing sam3gimpd (stub-capable, no torch) from $DaemonDir"
    }

    if (-not $Simulate) {
        if ($haveUv) {
            # A venv made by `uv venv` has no pip in it, so `python -m pip` fails
            # with "No module named pip"; uv installs into it by --python.
            # --reinstall-package: uv would otherwise keep an installed daemon of
            # the same version and ignore the new source.
            & $uv pip install --python $venvPython --no-config --reinstall-package sam3-gimp-daemon $requirement
        }
        else {
            & $venvPython -m pip install --upgrade pip
            & $venvPython -m pip install --upgrade $requirement
        }
        if ($LASTEXITCODE -ne 0) {
            Fail "sam3gimpd installation failed (exit $LASTEXITCODE)." `
                 "Check the messages above; the daemon itself is pure Python."
        }
        # Setup skips its own daemon step on this marker, so only a [runtime]
        # install may write it.
        if ($WithTorch) { Write-DaemonMarker -Venv $venv }
    }

    return $venv
}

# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
try {
    $scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
    $repoRoot  = Split-Path -Parent $scriptDir

    Write-Host ''
    Write-Host 'SAM 3 for GIMP - installer' -ForegroundColor White
    Write-Host '--------------------------' -ForegroundColor White
    if ($DryRun) { Write-Warn2 'DRY RUN - nothing will be written.' }

    $sourceDir = Get-SourceDir -Explicit $Source -ScriptDir $scriptDir
    $targetRoot = Get-GimpPluginDir -Explicit $PluginDir -Version $GimpVersion

    Write-Step 'Locating directories'
    Write-Info "source : $sourceDir"
    Write-Info "target : $targetRoot"

    Write-Step 'Installing the plug-in'
    $installed = Install-Plugin -SourceDir $sourceDir -TargetRoot $targetRoot `
                                -CleanFirst:$Clean -Simulate:$DryRun
    Write-Ok "plug-in installed at $installed"

    if ($SetupVenv) {
        $baseDir   = Get-AppBaseDir
        # The daemon ships inside the plug-in directory (sam3_gimp\_daemon); the
        # repository has no top-level daemon\ any more.
        $daemonDir = Join-Path $sourceDir '_daemon'
        Write-Step "Building the sam3gimpd environment under $baseDir"
        $savedIndexVars = Clear-IndexOverrides
        try {
            $venv = New-Sam3Venv -BaseDir $baseDir -DaemonDir $daemonDir `
                                 -WithTorch:$Torch -Simulate:$DryRun
        }
        finally {
            Restore-IndexOverrides -Saved $savedIndexVars
        }
        Write-Ok "environment ready at $venv"
        if (-not $Torch) {
            Write-Warn2 'torch was not installed: the daemon will only run in --stub mode.'
            Write-Warn2 'Re-run with -SetupVenv -Torch, or use the plug-in Setup dialog, to add it.'
        }
    }

    Write-Host ''
    Write-Host 'Next steps:' -ForegroundColor White
    Write-Info '1. Restart GIMP (plug-ins are only scanned at startup).'
    Write-Info '2. Filters > AI Segmentation > SAM 3 Setup / Doctor... to check the environment'
    Write-Info '   and, if you have not already, download the gated SAM 3 weights.'
    Write-Info '3. Open an image, then Filters > AI Segmentation > Segment interactively (canvas)...'
    Write-Host ''
}
catch {
    Write-Host ''
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    if ($_.ScriptStackTrace) { Write-Host $_.ScriptStackTrace -ForegroundColor DarkGray }
    exit 1
}
