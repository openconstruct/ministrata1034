# install.ps1 - set up ministrata-1034 on Windows (RX 6400 / 6500M class GPU, gfx1034, TheRock ROCm).
# The Windows port of install.sh, with the ROCm-from-wheels part of terminal/tools/hip/build_windows.bat.
#
#   .\install.ps1                          everything: venvs, engines, tokenizer packs, run configs
#   .\install.ps1 -NoBuild                skip the engine builds (e.g. already built)
#   .\install.ps1 -Models mellum-think    only some profiles (comma list; names as in ministrata.ps1 --list)
#   .\install.ps1 -ModelsDir E:\models    where the GGUF files live (default D:\models)
#
# Safe to re-run: finished steps are skipped (installs are stamped, builds are incremental, configs are
# rewritten from the committed ones every time).  Needs: Windows 10/11 x64, internet (VS Build Tools ~3 GB
# + ROCm wheels ~1.3 GB the first time), Python 3.10+ (3.12-3.14 tested; a 3.14 failure falls back to 3.12).
param(
  [string]$ModelsDir = 'D:\models',
  [string]$Models = 'mellum-think,minicpm5,minicpm5-nothink',
  [string]$ModelMap = '',
  [switch]$NoBuild,
  [string]$RocmVersion = '10.2.0a20260930',
  [string]$RocmIndex = 'https://nightly.repo.amd.com/rocm/whl-next/',
  [string]$Arch = 'gfx1034'
)
# Continue, not Stop: PS 5.1 wraps a native command's stderr lines in ErrorRecords whenever the
# caller captures output (the runner's *>&1), and Stop turns the first one fatal - pip's harmless
# "scripts not on PATH" warning killed a run that way.  Real failures are caught by the explicit
# $LASTEXITCODE checks below (and Die); stderr noise just flows to the log.
$ErrorActionPreference = 'Continue'
$Root = $PSScriptRoot
$T = Join-Path $Root 'terminal'
$M = Join-Path $Root 'models'
$RocmVenv = Join-Path $Root '.rocm-win'
$TermVenv = Join-Path $T '.venv'
$PY = Join-Path $TermVenv 'Scripts\python.exe'

function Step([string]$s) { Write-Host ''; Write-Host "== $s" -ForegroundColor Cyan }
function Warn([string]$s) { Write-Host "!! $s" -ForegroundColor Yellow }
function Die([string]$s) { Write-Host "xx $s" -ForegroundColor Red; exit 1 }

# The model file each profile runs here.  The README's quantizations (IQ3_M / Q3_K_M) are not the only ones
# the engine reads - the IQ4_XS files on this machine's disk run with the same profiles and the same tuning
# (context, KV, expert streaming, MTP); only the file changes.  Override with -ModelMap "name=path;...".
$ProfileModels = @{
  'mellum-think'     = 'mellum21\Mellum2.1-12B-A2.5B-Thinking-MTP-IQ4_XS.gguf'
  'mellum-instruct'  = 'mellum21\Mellum2.1-12B-A2.5B-Instruct-IQ4_XS.gguf'
  'minicpm5'         = 'MiniCPM5-15B-A2.5B\MiniCPM5-15B-A2.5B-IQ4_XS.gguf'
  'minicpm5-nothink' = 'MiniCPM5-15B-A2.5B\MiniCPM5-15B-A2.5B-IQ4_XS.gguf'
  # qwen4 profiles need the GSQ-RCO IQ2_S files + the pack step (install.sh section 5); the UD-IQ4_XS
  # shards on disk are a different format and are not mapped here.
}
if ($ModelMap) { foreach ($pair in ($ModelMap -split ';')) { $n, $sep, $p = $pair -split '=', 3; if ($n -and $p) { $ProfileModels[$n] = $p } } }

$profileList = @($Models -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })

# ---------------------------------------------------------------- 1. checks
Step 'checks'
$gpu = (Get-CimInstance Win32_VideoController | Select-Object -First 1).Name
Write-Host "GPU:  $gpu"
if ($gpu -notmatch 'Radeon') { Warn "this install is tuned for an AMD Radeon (gfx1034 class); the GPU here is '$gpu'" }
if (-not (Test-Path $ModelsDir)) { Warn "models dir $ModelsDir does not exist (the tokenizer/config steps need it)" }

# Python 3.10+: use whatever "python" resolves to (3.12-3.14 all work); the py launcher is only a fallback.
# No 2>$null / 2>&1 on these probes: under $ErrorActionPreference='Stop', redirecting a native command's
# stderr turns its output into a terminating error in Windows PowerShell 5.1 - the py stub's "[ERROR] No
# runtime installed for 3.13" message on stderr killed the first install run exactly this way.
$PyBase = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
  $out = & python -c "import sys; print(sys.executable)"
  if ($LASTEXITCODE -eq 0 -and $out) { $PyBase = ($out | Select-Object -First 1).Trim() }
}
if (-not $PyBase -and (Get-Command py -ErrorAction SilentlyContinue)) {
  foreach ($v in @('-3.12', '-3.13', '-3.11')) {
    $out = & py $v -c "import sys; print(sys.executable)"
    if ($LASTEXITCODE -eq 0 -and $out) { $PyBase = ($out | Select-Object -First 1).Trim(); break }
  }
}
if (-not $PyBase) { Die 'no Python 3.10+ found (winget install Python.Python.3.12)' }
$pyver = & $PyBase --version
Write-Host "Python: $PyBase ($pyver)"

# ---------------------------------------------------------------- 2. VS Build Tools (linker, CRT, Windows SDK)
Step 'VS 2022 Build Tools (C++ workload)'
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
function Find-Vs {
  if (-not (Test-Path $vswhere)) { return $null }
  return (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
}
$vs = Find-Vs
if (-not $vs) {
  # another install may already be running (the bootstrap script launches one detached): wait for it
  if (Get-Process winget, vs_installer, vs_buildtools -ErrorAction SilentlyContinue) {
    Write-Host 'a VS installation is already running - waiting for it (up to 30 min)...'
    for ($i = 0; $i -lt 180; $i++) {
      Start-Sleep 10
      $vs = Find-Vs
      if ($vs) { break }
      if (-not (Get-Process winget, vs_installer, vs_buildtools -ErrorAction SilentlyContinue)) {
        for ($j = 0; $j -lt 12; $j++) { Start-Sleep 5; $vs = Find-Vs; if ($vs) { break } }   # final installer finishing up
        if ($vs) { break }
        break
      }
    }
  }
}
if (-not $vs) {
  # The bootstrapper itself, not winget --override: winget's override quoting dropped the workload once
  # (BuildTools installed, no VC++ toolset).  On a machine with no BuildTools at all this installs both.
  Write-Host 'installing VS 2022 Build Tools + C++ workload (a few GB, several minutes)...'
  $setupExe = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\setup.exe"
  $btPath = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
  if (Test-Path $setupExe) {
    # Direct engine call, NOT the bootstrapper: vs_buildtools.exe keeps diverting to /finalizeInstall
    # on a machine with a half-installed VS - it "completes" the pending skeleton and ignores --add,
    # leaving an instance with no MSVC toolset (vswhere -requires VC.Tools.x86.x64 stays empty).
    # The engine's modify/install with --add does the real work.  Start-Process -Wait because both
    # setup.exe and the bootstrapper are GUI-subsystem apps the call operator would not block on.
    $verb = if (Test-Path $btPath) { 'modify' } else { 'install' }
    # The path has spaces - Start-Process joins ArgumentList with spaces and does NOT auto-quote,
    # so the engine would see --installPath C:\Program and fail with exit 1.  Embed the quotes.
    $p = Start-Process -FilePath $setupExe -ArgumentList $verb,'--installPath',( '"' + $btPath + '"' ),'--add','Microsoft.VisualStudio.Workload.VCTools','--add','Microsoft.VisualStudio.Component.VC.Tools.x86.x64','--quiet','--norestart' -Wait -PassThru
  } else {
    $bt = Join-Path $env:TEMP 'vs_buildtools.exe'
    if (-not (Test-Path $bt)) {
      Invoke-WebRequest -Uri 'https://aka.ms/vs/17/release/vs_buildtools.exe' -OutFile $bt -UseBasicParsing
    }
    $p = Start-Process -FilePath $bt -ArgumentList '--add','Microsoft.VisualStudio.Workload.VCTools','--quiet','--wait','--norestart' -Wait -PassThru
  }
  if ($p.ExitCode -ne 0 -and $p.ExitCode -ne 3010) { Die "VS Build Tools install failed (exit $($p.ExitCode))" }
  $vs = Find-Vs
}
if (-not $vs) { Die 'VS Build Tools installed but no VC++ toolset found' }
Write-Host "VS: $vs"

# ---------------------------------------------------------------- 3. terminal venv (server + cmake + ninja)
Step 'python venv (terminal\.venv)'
function New-TermVenv([string]$Py) {
  if (Test-Path $TermVenv) { Remove-Item -Recurse -Force $TermVenv }
  & $Py -m venv $TermVenv
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $PY)) { Die "venv creation failed ($Py)" }
  & $PY -m pip install -q --upgrade pip
}
function Install-Reqs {
  & $PY -m pip install -q -r (Join-Path $T 'requirements.txt')
  if ($LASTEXITCODE -ne 0) { return $false }
  & $PY -m pip install -q -r (Join-Path $T 'requirements-build.txt')   # cmake + ninja wheels
  return $true
}
New-TermVenv $PyBase
if (-not (Install-Reqs)) {
  Warn 'the requirements did not install on this Python - trying 3.12'
  $alt = $null
  if (Get-Command py -ErrorAction SilentlyContinue) {
    $out = & py -3.12 -c "import sys; print(sys.executable)"
    if ($LASTEXITCODE -eq 0 -and $out) { $alt = ($out | Select-Object -First 1).Trim() }
  }
  if (-not $alt) {
    Write-Host 'installing Python 3.12 (winget)...'
    winget install -e --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
    $out = & py -3.12 -c "import sys; print(sys.executable)"
    if ($LASTEXITCODE -eq 0 -and $out) { $alt = ($out | Select-Object -First 1).Trim() }
  }
  if (-not $alt) { Die 'no working Python for the requirements (see the pip error above)' }
  $PyBase = $alt
  New-TermVenv $PyBase
  if (-not (Install-Reqs)) { Die 'the requirements did not install on Python 3.12 either' }
}
Write-Host "ok: $(& $PY --version)"

# ---------------------------------------------------------------- 4. ROCm (TheRock wheels) into .rocm-win
Step 'ROCm (TheRock wheels) into .rocm-win'
$RocmPy = Join-Path $RocmVenv 'Scripts\python.exe'
if (-not (Test-Path $RocmPy)) {
  & $PyBase -m venv $RocmVenv
  if ($LASTEXITCODE -ne 0) { Die 'ROCm venv creation failed' }
}
$stamp = Join-Path $RocmVenv 'ministrata-rocm.txt'
$extras = "libraries,devel,device-$Arch"
$want = "$RocmVersion $extras"
$have = if (Test-Path $stamp) { (Get-Content $stamp -Raw).Trim() } else { '' }
if ($have -ne $want) {
  Write-Host "installing ROCm $RocmVersion [$extras] (~1.3 GB download)..."
  & $RocmPy -m pip install --disable-pip-version-check --no-cache-dir --index-url $RocmIndex "rocm[$extras]==$RocmVersion"
  if ($LASTEXITCODE -ne 0) { Die 'ROCm wheel install failed' }
  & $RocmPy -m rocm_sdk init
  if ($LASTEXITCODE -ne 0) { Die 'rocm_sdk init failed' }
  Set-Content -Path $stamp -Value $want -Encoding ascii
} else {
  Write-Host "have ROCm $RocmVersion [$extras]"
}
$Rocm = (& $RocmPy -m rocm_sdk path --root).Trim()
if (-not $Rocm -or -not (Test-Path $Rocm)) { Die 'rocm_sdk path --root gave nothing usable' }
Write-Host "ROCm: $Rocm"

# ---------------------------------------------------------------- 5. engines
if (-not $NoBuild) {
  Step 'build engines (10-30 min the first time)'
  $what = if ($profileList -contains 'qwen4' -or $profileList -contains 'qwen4-nothink' -or $profileList -contains 'qwen4-64k') { 'all' } else { 'poly' }
  & (Join-Path $Root 'build.ps1') -What $what -Arch $Arch
  if ($LASTEXITCODE -ne 0) { Die 'engine build failed (see build.ps1 output above)' }
}

# ---------------------------------------------------------------- 6. tokenizer packs
Step 'tokenizer packs (models\packs\...)'
foreach ($name in $profileList) {
  if (-not $ProfileModels.ContainsKey($name)) { Warn "no model file mapped for '$name' (skip)"; continue }
  $gguf = Join-Path $ModelsDir $ProfileModels[$name]
  if (-not (Test-Path $gguf)) { Warn "model file missing: $gguf (skip $name)"; continue }
  $pack = switch ($name) {
    'mellum-think'     { 'think' }
    'mellum-instruct'  { 'instruct' }
    'minicpm5'         { 'minicpm5' }
    'minicpm5-nothink' { 'minicpm5' }
    default            { $name }
  }
  $out = Join-Path $M "packs\$pack"
  if (Test-Path (Join-Path $out 'tokenizer\vocab.json')) { Write-Host "have models\packs\$pack\tokenizer"; continue }
  Write-Host "extract: $($ProfileModels[$name]) -> models\packs\$pack\tokenizer"
  & $PY (Join-Path $T 'tools\strata_tokenizer.py') --gguf $gguf --out $out --check
  if ($LASTEXITCODE -ne 0) { Die "tokenizer extraction failed for $name" }
}

# ---------------------------------------------------------------- 7. run configs
Step 'run configs'
# NOT $modelMap: PowerShell variables are case-insensitive, so $modelMap IS the [string]$ModelMap
# parameter above - its type constraint survives the assignment, $modelMap = @() coerces to '' and
# every += becomes string concatenation (one "a=1b=2" string instead of an array).  $modelPairs.
$modelPairs = @()
foreach ($name in $profileList) {
  if ($ProfileModels.ContainsKey($name)) {
    $gguf = Join-Path $ModelsDir $ProfileModels[$name]
    if (Test-Path $gguf) { $modelPairs += "$name=$gguf" }
  }
}
& $PY (Join-Path $T 'tools\win_rewrite_configs.py') --root $Root --rocm $Rocm --profiles ($profileList -join ',') --models ($modelPairs -join ';')
if ($LASTEXITCODE -ne 0) { Die 'config rewrite failed' }

# ---------------------------------------------------------------- 8. done
Step 'done'
Write-Host 'start one:  ministrata.cmd mellum-think     (OpenAI API at http://localhost:8080/v1)'
Write-Host 'the list:   ministrata.cmd --list'
Write-Host ''
Write-Host 'note: the rocBLAS tuning tables in terminal\tools\hip were made against the Linux rocBLAS build;'
Write-Host '      the engine skips a table whose rocBLAS version does not match (everything works, prefill is'
Write-Host '      ~12-37% slower).  Regenerate them for the Windows rocBLAS with tune_rocblas when it matters.'