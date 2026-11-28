<#
.SYNOPSIS
    Builds a self-contained Windows GitHub Release zip for FullTide (no Rust or ROCm SDK needed by end users).

.EXAMPLE
    .\scripts\package-release.ps1
    .\scripts\package-release.ps1 -SkipBuild
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$NoProbe,
    # Kernel builds to embed, comma-separated (default: dual-arch RDNA 4 gfx1201 + gfx1200).
    [string]$Arch = "gfx1201,gfx1200",
    [string]$TargetDir = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $version = (Get-Content (Join-Path $repoRoot "VERSION") -Raw).Trim()
    if ([string]::IsNullOrWhiteSpace($version)) {
        throw "VERSION file is empty."
    }

    $cargoArgs = @("build", "--release", "-p", "smalltide-cli")
    if (-not [string]::IsNullOrWhiteSpace($TargetDir)) {
        $cargoArgs += @("--target-dir", $TargetDir)
    }

    if (-not $SkipBuild) {
        Write-Host "[package] Building release binary for $Arch ..."
        $env:SMALLTIDE_HIP_ARCH = $Arch
        & cargo @cargoArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release failed (exit $LASTEXITCODE). If fulltide.exe is currently running, stop the server first, pass -TargetDir target\pkg-build, or pass -SkipBuild."
        }
    }

    $baseTarget = if ([string]::IsNullOrWhiteSpace($TargetDir)) { Join-Path $repoRoot "target" } elseif ([System.IO.Path]::IsPathRooted($TargetDir)) { $TargetDir } else { Join-Path $repoRoot $TargetDir }
    $exePath = Join-Path $baseTarget "release\fulltide.exe"
    if (-not (Test-Path $exePath)) {
        throw "Release binary not found at $exePath"
    }

    if (-not $NoProbe) {
        Write-Host "[package] Verifying embedded .hsaco kernels via probe..."
        $probeOut = & $exePath probe 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "fulltide.exe probe failed:`n$($probeOut -join "`n")"
        }
        $hsacoLine = $probeOut | Where-Object { $_ -match "Embedded HSACO\s*:\s*(\d+)\s*bytes" }
        if (-not $hsacoLine -or ([int]$Matches[1] -le 0)) {
            throw "Embedded HSACO is 0 bytes! Rebuild with AMD ROCm HIP SDK (hipcc) installed before releasing."
        }
        Write-Host "[package] $hsacoLine"
    }

    $pkgName = "FullTide-v$version-windows-x64-rdna4"
    $distDir = Join-Path $repoRoot "dist"
    $stageDir = Join-Path $distDir $pkgName
    $zipPath = Join-Path $distDir "$pkgName.zip"
    $shaPath = "$zipPath.sha256"

    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    if (Test-Path $zipPath)  { Remove-Item -Force $zipPath }
    if (Test-Path $shaPath)  { Remove-Item -Force $shaPath }

    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "profiles") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "bench") | Out-Null

    # Core binary (self-contained, with embedded .hsaco kernels for every architecture in $Arch)
    Copy-Item $exePath (Join-Path $stageDir "fulltide.exe")

    # Launcher, config template, docs & license
    foreach ($f in @("fulltide.cmd", ".env.example", "README.md", "LICENSE", "CREDITS.md", "LIMITATIONS.md", "VERSION")) {
        $src = Join-Path $repoRoot $f
        if (-not (Test-Path $src)) { throw "Missing required release file: $f" }
        Copy-Item $src (Join-Path $stageDir $f)
    }

    # Optional resumable model downloader script
    $dlScript = Join-Path $repoRoot "scripts\download_inkling2.ps1"
    if (Test-Path $dlScript) {
        New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "scripts") | Out-Null
        Copy-Item $dlScript (Join-Path $stageDir "scripts\download_inkling2.ps1")
    }

    # Fresh-start aggregate routing priors (floats only, no user data)
    Copy-Item (Join-Path $repoRoot "profiles\inkling2-mini-priors.json") (Join-Path $stageDir "profiles\inkling2-mini-priors.json")

    # Benchmark harness
    foreach ($bf in (Get-ChildItem (Join-Path $repoRoot "bench") -File)) {
        Copy-Item $bf.FullName (Join-Path $stageDir ("bench\" + $bf.Name))
    }

    Write-Host "[package] Creating $zipPath ..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stageDir,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $true
    )

    $hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
    "$hash  $pkgName.zip" | Set-Content -Encoding Ascii $shaPath

    $sizeMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
    Write-Host ""
    Write-Host "[package] Release bundle ready!"
    Write-Host "  Archive : $zipPath ($sizeMb MB)"
    Write-Host "  SHA256  : $hash"
    Write-Host "  Staging : $stageDir"
} finally {
    Pop-Location
}
