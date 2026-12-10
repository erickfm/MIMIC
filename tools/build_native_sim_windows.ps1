<#
Build the native (decomp) Melee simulator on a Windows player's machine, against their own ISO.

The Windows counterpart of tools/build_native_sim.sh. It fetches Hero88go/melee-unlocked at the
pinned commit (tools/patches/melee-unlocked-commit.txt) and its doldecomp/melee submodule, applies
our patches (tools/patches/melee-unlocked-mimic.patch, melee-decomp-mimic.patch), and builds the
headless sim with MinGW-w64 GCC 14.2.0 (GCC is required: the game needs scalar_storage_order).
The result holds decompiled game code built on this machine: it must never be redistributed,
uploaded or bundled into an installer. Each player builds their own.

USAGE (non-interactive; this is how an installer calls it):

  powershell.exe -NoProfile -ExecutionPolicy Bypass -File build_native_sim_windows.ps1 `
      -Iso "C:\path\to\Melee.iso" [-DataDir "%LOCALAPPDATA%\Drill"] [-Python C:\...\python.exe] `
      [-Git C:\...\git.exe] [-Jobs N] [-NoInstall]

  -Iso       Required. Uncompressed NTSC 1.02 rev 2 image (SHA-1 d4e70c064cc714ba8400a849cf299dbd1aa326fc).
  -DataDir   The app's data folder (default %LOCALAPPDATA%\Drill). Everything goes under <DataDir>\sim.
             Keep it short and ASCII: GCC on Windows can't take non-ASCII paths (the script falls
             back to the 8.3 short name when it can) and object paths approach 260 characters.
  -Python    Python 3.8+ to use for upstream's build scripts (default: py -3, then python).
  -Git       git.exe to use (default: git on PATH, then the usual Git for Windows locations).
  -Jobs      Parallel compile jobs (default: number of logical CPUs).
  -NoInstall Never run winget; fail with exit code 3 when Python or Git is missing.

  Python and Git are installed with winget (user scope) when missing and -NoInstall is not given.
  The compiler (WinLibs GCC 14.2.0 UCRT, with its CMake 3.31 and Ninja) is a pinned zip, checked by
  SHA-256 and unpacked under <DataDir>\sim\toolchain: no admin rights, and every player gets the
  same compiler. (winget's WinLibs package follows the newest GCC, and a different compiler could
  change floating-point results.)

OUTPUT, under <DataDir>\sim:
  melee-unlocked\build-win\port\linux\melee_linux.exe   the sim (with melee_game.dll beside it)
  melee-unlocked\                                       its working directory (holds port\slippi_sys_playback)
  sim.json                                              {exe, cwd, game_library, commit, patch_sha1, compiler, built}
                                                        (also written as <DataDir>\drill-sim.json; UTF-8, no BOM)
  logs\*.log                                            one log per step
  card\                                                 memory-card folder used by the smoke test
  The last line on stdout is "SIM_EXE=<full path to melee_linux.exe>". Progress lines start with "[n/6]".
  rlvr/sim/melee_sim.py runs it with cwd = the melee-unlocked folder (exe.parents[3]); set
  DRILL_SIM_EXE to the exe for it to use this build by default.
  Re-running over the same -DataDir is safe and cheap: kept sources and an incremental build.

EXIT CODES:
  0  built and the smoke test passed (re-running is cheap: sources are kept, the build is incremental)
  1  bad arguments, or an unexpected error (message on stderr)
  2  the ISO is missing or is not the NTSC 1.02 rev 2 image the sim needs
  3  a required tool (Python, Git) is missing and could not be installed
  4  a download or fetch failed (network, or a checksum mismatch)
  5  applying the patches or the build failed (see the step's log under <DataDir>\sim\logs)
  6  the smoke test (600 headless frames from boot) failed
  7  <DataDir> can't be used (non-ASCII without an 8.3 short name, or not writable)
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Iso,
    [string]$DataDir = (Join-Path $env:LOCALAPPDATA 'Drill'),
    [string]$Python = '',
    [string]$Git = '',
    [int]$Jobs = 0,
    [switch]$NoInstall
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # Invoke-WebRequest is many times slower with the progress bar

# ---- pins ----
$IsoSha1 = 'd4e70c064cc714ba8400a849cf299dbd1aa326fc'
$UpstreamUrl = 'https://github.com/Hero88go/melee-unlocked.git'
$WinLibsUrl = 'https://github.com/brechtsanders/winlibs_mingw/releases/download/14.2.0posix-12.0.0-ucrt-r3/winlibs-x86_64-posix-seh-gcc-14.2.0-mingw-w64ucrt-12.0.0-r3.zip'
$WinLibsSha256 = '88868d745b807f083a117ff69348d8bc021ad7389aa503379dbed1866efcaeb9'
$WinLibsName = 'winlibs-gcc-14.2.0-ucrt-r3'
$PatchDir = Join-Path $PSScriptRoot 'patches'

function Fail([int]$Code, [string]$Message) {
    [Console]::Error.WriteLine("ERROR: $Message")
    exit $Code
}
function Step([int]$N, [string]$Text) { Write-Output "[$N/6] $Text" }

# One argument for a Windows command line (CommandLineToArgvW rules).
function Quote-Arg([string]$A) {
    if ($A -ne '' -and $A -notmatch '[\s"]') { return $A }
    $s = $A -replace '(\\*)"', '$1$1\"'
    $s = $s -replace '(\\+)$', '$1$1'
    return '"' + $s + '"'
}

# Run a program, its stdout and stderr to <logs>\<Log>.log and .err.log (live, so a caller can
# follow progress); returns the exit code.
function Invoke-Logged([string]$File, [string[]]$Arguments, [string]$Log, [string]$WorkDir = $null) {
    if (-not $WorkDir) { $WorkDir = (Get-Location).Path }
    $out = Join-Path $script:LogDir "$Log.log"
    $err = Join-Path $script:LogDir "$Log.err.log"
    Add-Content -Path $out -Value ("> " + $File + " " + (($Arguments | ForEach-Object { Quote-Arg $_ }) -join ' '))
    $p = Start-Process -FilePath $File -ArgumentList (($Arguments | ForEach-Object { Quote-Arg $_ }) -join ' ') `
        -WorkingDirectory $WorkDir -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput "$out.part" -RedirectStandardError "$err.part"
    foreach ($pair in @(@("$out.part", $out), @("$err.part", $err))) {
        if (Test-Path $pair[0]) {
            Get-Content -Path $pair[0] | Add-Content -Path $pair[1]
            Remove-Item $pair[0] -Force
        }
    }
    return $p.ExitCode
}

# Run a program for its stdout (stderr dropped). Windows PowerShell 5.1 turns a native program's
# stderr into errors, which 'Stop' would throw on, so this runs with 'Continue'. $LASTEXITCODE is set.
function Invoke-Native([string]$File, [string[]]$Arguments) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try { return (& $File @Arguments 2>$null) } finally { $ErrorActionPreference = $old }
}

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
}

function Install-WithWinget([string]$Id) {
    if ($NoInstall) { return $false }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { return $false }
    Write-Output "  Installing $Id with winget ..."
    $common = @('install', '--id', $Id, '-e', '--silent', '--accept-source-agreements', '--accept-package-agreements')
    Invoke-Native 'winget' ($common + @('--scope', 'user')) | Out-Null
    if ($LASTEXITCODE -ne 0) { Invoke-Native 'winget' $common | Out-Null }
    Refresh-Path
    return $true
}

function Find-Python {
    $candidates = @()
    if ($Python) { $candidates += , @($Python) }
    $candidates += , @('py', '-3')
    $candidates += , @('python')
    $candidates += , @('python3')
    foreach ($c in $candidates) {
        $exe = $c[0]
        $rest = @()
        if ($c.Count -gt 1) { $rest = $c[1..($c.Count - 1)] }
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $path = Invoke-Native $exe ($rest + @('-c', 'import sys; assert sys.version_info >= (3, 8); print(sys.executable)'))
            if ($LASTEXITCODE -eq 0 -and $path -and (Test-Path "$path".Trim())) { return "$path".Trim() }
        } catch { }
    }
    return $null
}

function Find-Git {
    if ($Git) { if (Test-Path $Git) { return (Resolve-Path $Git).Path } else { return $null } }
    $cmd = Get-Command git -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($p in @("$env:ProgramFiles\Git\cmd\git.exe", "$env:LOCALAPPDATA\Programs\Git\cmd\git.exe")) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

# An ASCII spelling of a folder (GCC on Windows takes file names in the ANSI code page).
function Get-AsciiPath([string]$Path) {
    if ($Path -notmatch '[^\x20-\x7E]') { return $Path }
    try {
        $short = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($Path).ShortPath
        if ($short -and $short -notmatch '[^\x20-\x7E]') { return $short }
    } catch { }
    return $null
}

function Sha1-Hex([byte[]]$Bytes) {
    $h = [System.Security.Cryptography.SHA1]::Create()
    return (($h.ComputeHash($Bytes) | ForEach-Object { $_.ToString('x2') }) -join '')
}


try {
    # ---- arguments, ISO ----
    if (-not (Test-Path -LiteralPath $Iso -PathType Leaf)) { Fail 2 "ISO not found: $Iso" }
    $Iso = (Resolve-Path -LiteralPath $Iso).Path
    foreach ($f in @('melee-unlocked-commit.txt', 'melee-unlocked-mimic.patch', 'melee-decomp-mimic.patch')) {
        if (-not (Test-Path (Join-Path $PatchDir $f))) { Fail 1 "missing $f in $PatchDir (ship tools\patches beside this script)" }
    }
    if ($Jobs -le 0) { $Jobs = [Environment]::ProcessorCount }

    Step 1 'Checking the ISO'
    $sha = (Get-FileHash -LiteralPath $Iso -Algorithm SHA1).Hash.ToLower()
    if ($sha -ne $IsoSha1) { Fail 2 "$Iso is not the NTSC 1.02 rev 2 image the sim needs (SHA-1 $IsoSha1, got $sha)" }

    try { New-Item -ItemType Directory -Force -Path $DataDir | Out-Null } catch { Fail 7 "cannot create $DataDir" }
    $DataDir = Get-AsciiPath (Resolve-Path $DataDir).Path
    if (-not $DataDir) { Fail 7 'the data folder has non-ASCII characters and no 8.3 short name; pass -DataDir with an ASCII path' }
    $SimDir = Join-Path $DataDir 'sim'
    $Src = Join-Path $SimDir 'melee-unlocked'
    $script:LogDir = Join-Path $SimDir 'logs'
    New-Item -ItemType Directory -Force -Path $SimDir, $script:LogDir, (Join-Path $SimDir 'downloads') | Out-Null
    Get-ChildItem $script:LogDir -Filter '*.log' -ErrorAction SilentlyContinue | Remove-Item -Force
    if ($Src.Length -gt 80) { Write-Output "  Warning: $Src is long; object paths may pass 260 characters." }

    # ---- tools ----
    Step 2 'Tools: Python, Git, MinGW-w64 GCC 14.2.0'
    $py = Find-Python
    if (-not $py -and (Install-WithWinget 'Python.Python.3.12')) { $py = Find-Python }
    if (-not $py) { Fail 3 'Python 3.8+ not found (install it, or pass -Python)' }
    $pyDir = Get-AsciiPath (Split-Path $py)   # Ninja starts Python with an ANSI command line
    if ($pyDir) { $py = Join-Path $pyDir (Split-Path $py -Leaf) }
    $git = Find-Git
    if (-not $git -and (Install-WithWinget 'Git.Git')) { $git = Find-Git }
    if (-not $git) { Fail 3 'Git not found (install Git for Windows, or pass -Git)' }
    # Upstream's prepare script calls plain "git". Every git process: checkouts byte for byte (no CRLF
    # conversion; the patches need upstream's exact bytes) and long paths.
    $env:Path = (Split-Path $git) + ';' + (Split-Path $py) + ';' + $env:Path
    $env:GIT_CONFIG_COUNT = '3'
    $env:GIT_CONFIG_KEY_0 = 'core.autocrlf';  $env:GIT_CONFIG_VALUE_0 = 'false'
    $env:GIT_CONFIG_KEY_1 = 'core.longpaths'; $env:GIT_CONFIG_VALUE_1 = 'true'
    $env:GIT_CONFIG_KEY_2 = 'advice.detachedHead'; $env:GIT_CONFIG_VALUE_2 = 'false'

    $Mingw = Join-Path $SimDir "toolchain\$WinLibsName\mingw64"
    if (-not (Test-Path (Join-Path $Mingw 'bin\gcc.exe'))) {
        $zip = Join-Path $SimDir "downloads\$WinLibsName.zip"
        if (-not (Test-Path $zip) -or (Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $WinLibsSha256) {
            Write-Output '  Downloading WinLibs GCC 14.2.0 (about 250 MB) ...'
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            try { Invoke-WebRequest -Uri $WinLibsUrl -OutFile $zip -UseBasicParsing } catch { Fail 4 "download failed: $WinLibsUrl ($_)" }
            if ((Get-FileHash $zip -Algorithm SHA256).Hash.ToLower() -ne $WinLibsSha256) {
                Remove-Item $zip -Force
                Fail 4 'the WinLibs download does not match its pinned SHA-256'
            }
        }
        Write-Output '  Unpacking the compiler ...'
        $dest = Join-Path $SimDir "toolchain\$WinLibsName"
        if (Test-Path $dest) { Remove-Item $dest -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $dest | Out-Null
        $tar = Join-Path $env:SystemRoot 'System32\tar.exe'
        $unpacked = $false
        if (Test-Path $tar) { Invoke-Native $tar @('-xf', $zip, '-C', $dest) | Out-Null; $unpacked = ($LASTEXITCODE -eq 0) }
        if (-not $unpacked) { Expand-Archive -LiteralPath $zip -DestinationPath $dest -Force }
        if (-not (Test-Path (Join-Path $Mingw 'bin\gcc.exe'))) { Fail 4 'the compiler zip did not unpack as expected' }
    }
    $MingwFwd = $Mingw -replace '\\', '/'
    $cmake = Join-Path $Mingw 'bin\cmake.exe'
    $env:Path = (Join-Path $Mingw 'bin') + ';' + $env:Path

    # ---- sources (pinned), patches ----
    Step 3 'Sources: melee-unlocked + doldecomp/melee at the pinned commits, MIMIC patches'
    $commit = (Get-Content (Join-Path $PatchDir 'melee-unlocked-commit.txt') -TotalCount 1).Trim()
    # The patches are applied byte for byte: they hold LF lines and, for upstream's CRLF files, CRLF
    # lines. Ship them unconverted (git leaves a file that has CRs alone on checkout).
    $patchFile = Join-Path $PatchDir 'melee-unlocked-mimic.patch'
    $decompFile = Join-Path $PatchDir 'melee-decomp-mimic.patch'
    $patchBytes = [System.IO.File]::ReadAllBytes($patchFile)
    $decompBytes = [System.IO.File]::ReadAllBytes($decompFile)
    # Same stamp as build_native_sim.sh: the commit and the SHA-1 of both patches, concatenated.
    $patchSha = Sha1-Hex ([byte[]]($patchBytes + $decompBytes))
    $want = "$commit $patchSha"
    $stamp = Join-Path $SimDir '.applied'
    $have = ''
    if ((Test-Path $stamp) -and (Test-Path (Join-Path $Src '.git'))) { $have = "$(Get-Content $stamp -TotalCount 1)".Trim() }
    if ($have -ne $want) {
        if (-not (Test-Path (Join-Path $Src '.git'))) {
            New-Item -ItemType Directory -Force -Path $Src | Out-Null
            if ((Invoke-Logged $git @('-C', $Src, 'init', '-q') 'git') -ne 0) { Fail 5 'git init failed' }
            if ((Invoke-Logged $git @('-C', $Src, 'remote', 'add', 'origin', $UpstreamUrl) 'git') -ne 0) { Fail 5 'git remote add failed' }
        }
        $head = Invoke-Native $git @('-C', $Src, 'rev-parse', 'HEAD')
        if ($LASTEXITCODE -ne 0 -or "$head".Trim() -ne $commit) {
            Write-Output "  Fetching melee-unlocked @ $($commit.Substring(0, 7)) ..."
            if ((Invoke-Logged $git @('-C', $Src, 'fetch', '-q', '--depth', '1', 'origin', $commit) 'git') -ne 0) { Fail 4 'fetching melee-unlocked failed' }
        }
        if ((Invoke-Logged $git @('-C', $Src, 'checkout', '-q', '-f', $commit) 'git') -ne 0) { Fail 5 'git checkout failed' }
        if ((Invoke-Logged $git @('-C', $Src, 'clean', '-fdq', '-e', 'build-win', '-e', 'build-win-game') 'git') -ne 0) { Fail 5 'git clean failed' }
        Write-Output '  Fetching doldecomp/melee (the pinned submodule) ...'
        if ((Invoke-Logged $git @('-C', $Src, 'submodule', 'update', '-q', '--init', '--depth', '1', 'sourceport/extern/melee') 'git') -ne 0) { Fail 4 'fetching the doldecomp submodule failed' }
        $sub = Join-Path $Src 'sourceport\extern\melee'
        if ((Invoke-Logged $git @('-C', $sub, 'checkout', '-q', '-f', '.') 'git') -ne 0) { Fail 5 'git checkout (submodule) failed' }
        if ((Invoke-Logged $git @('-C', $sub, 'clean', '-fdxq') 'git') -ne 0) { Fail 5 'git clean (submodule) failed' }
        if ((Invoke-Logged $py @((Join-Path $Src 'tools\prepare_native_sources.py')) 'prepare' $Src) -ne 0) { Fail 5 "upstream's native source preparation failed" }
        if ((Invoke-Logged $git @('-C', $Src, 'apply', $patchFile) 'patch') -ne 0) { Fail 5 'the MIMIC patch did not apply' }
        if ((Invoke-Logged $git @('-C', $sub, 'apply', $decompFile) 'patch') -ne 0) { Fail 5 'the MIMIC decomp patch did not apply' }
        Set-Content -Path $stamp -Value $want -Encoding ASCII
        Write-Output "  Sources at $($commit.Substring(0, 7)) + MIMIC patch."
    } else {
        Write-Output "  Sources up to date ($($commit.Substring(0, 7)) + MIMIC patch)."
    }

    # ---- build ----
    $toolchain = "$Src\sourceport\cmake\mingw-w64-x86_64.cmake" -replace '\\', '/'
    $common = @('-G', 'Ninja', "-DCMAKE_TOOLCHAIN_FILE=$toolchain", "-DMELEE_MINGW_ROOT=$MingwFwd",
                "-DCMAKE_MAKE_PROGRAM=$MingwFwd/bin/ninja.exe", "-DCMAKE_RC_COMPILER=$MingwFwd/bin/windres.exe",
                "-DPython3_EXECUTABLE=$($py -replace '\\', '/')", '-DCMAKE_BUILD_TYPE=Release', '-DMELEE_CPU_BASELINE=AVX2')
    Step 4 "Building the game library (first time: several minutes, $Jobs jobs)"
    if ((Invoke-Logged $cmake (@('-S', 'sourceport/game', '-B', 'build-win-game') + $common) 'configure-game' $Src) -ne 0) { Fail 5 "configuring the game failed; see $LogDir\configure-game*.log" }
    if ((Invoke-Logged $cmake @('--build', 'build-win-game', '--target', 'melee_game', '-j', "$Jobs") 'build-game' $Src) -ne 0) { Fail 5 "building the game failed; see $LogDir\build-game*.log" }
    Step 5 'Building the sim host'
    $gameDll = "$Src\build-win-game\melee_game.dll" -replace '\\', '/'
    if ((Invoke-Logged $cmake (@('-S', '.', '-B', 'build-win', '-DMELEE_BUILD_NATIVE_LINUX=ON', '-DMELEE_LINUX_GRAPHICS=OFF', "-DMELEE_LINUX_GAME_LIBRARY=$gameDll") + $common) 'configure-host' $Src) -ne 0) { Fail 5 "configuring the host failed; see $LogDir\configure-host*.log" }
    if ((Invoke-Logged $cmake @('--build', 'build-win', '--target', 'melee_linux', '-j', "$Jobs") 'build-host' $Src) -ne 0) { Fail 5 "building the host failed; see $LogDir\build-host*.log" }
    $exe = Join-Path $Src 'build-win\port\linux\melee_linux.exe'
    if (-not (Test-Path $exe)) { Fail 5 'the build did not produce melee_linux.exe' }
    # The host copies the library beside itself only when it relinks; a game-only change would leave a stale copy.
    try { Copy-Item -Force (Join-Path $Src 'build-win-game\melee_game.dll') (Join-Path $Src 'build-win\port\linux\melee_game.dll') } catch { Fail 5 "cannot copy melee_game.dll beside the exe: $_" }

    # ---- smoke test: boot to the menus headless ----
    Step 6 'Smoke test: 600 frames headless'
    $card = Join-Path $SimDir 'card'
    New-Item -ItemType Directory -Force -Path $card | Out-Null
    if ((Invoke-Logged $exe @('--iso', $Iso, '--headless', '--fast', '--frames', '600', '--card-dir', $card) 'smoke' $Src) -ne 0) { Fail 6 "the smoke test failed; see $LogDir\smoke*.log" }

    $gcc = (Invoke-Native (Join-Path $Mingw 'bin\gcc.exe') @('--version') | Select-Object -First 1)
    $info = [ordered]@{
        exe = $exe; cwd = $Src; game_library = (Join-Path $Src 'build-win\port\linux\melee_game.dll')
        commit = $commit; patch_sha1 = $patchSha; compiler = "$gcc"; built = (Get-Date).ToString('o')
    }
    # UTF-8 without a BOM (JSON.parse rejects one); the same file in two places.
    $json = $info | ConvertTo-Json
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText((Join-Path $SimDir 'sim.json'), $json, $utf8)
    [System.IO.File]::WriteAllText((Join-Path $DataDir 'drill-sim.json'), $json, $utf8)
    Write-Output "  Native sim ready: $exe"
    Write-Output "SIM_EXE=$exe"
    exit 0
} catch {
    [Console]::Error.WriteLine("ERROR: $($_.Exception.Message)")
    exit 1
}
