param(
  [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path,
  [string]$Remote = "origin",
  [string]$Branch = "",
  [string]$Message = "",
  [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Read-PatternFile([string]$path) {
  if (-not (Test-Path -LiteralPath $path)) { return @() }
  $lines = Get-Content -LiteralPath $path -Encoding UTF8
  return $lines |
    ForEach-Object { $_.Trim() } |
    Where-Object { $_ -and (-not $_.StartsWith("#")) }
}

function Normalize-RelPath([string]$p) {
  return ($p -replace "\\", "/")
}

function Matches-AnyPattern([string]$relPath, [string[]]$patterns) {
  foreach ($pat in $patterns) {
    if ($relPath -like $pat) { return $true }
  }
  return $false
}

Push-Location -LiteralPath $RepoRoot
try {
  if (-not $Branch) {
    $Branch = (git rev-parse --abbrev-ref HEAD).Trim()
  }

  $includeFile = Join-Path $RepoRoot ".autopush.include"
  $excludeFile = Join-Path $RepoRoot ".autopush.exclude"
  $includePatterns = Read-PatternFile $includeFile
  $excludePatterns = Read-PatternFile $excludeFile

  # 1) Tracked files: stage modifications/deletions
  if ($DryRun) { Write-Host "[DRYRUN] git add -u" } else { git add -u }

  # 2) Untracked files: stage allowlist minus denylist
  $raw = git ls-files --others --exclude-standard -z
  $untracked = @()
  if ($raw) { $untracked = $raw -split [char]0 | Where-Object { $_ } }

  $toAdd = @()
  foreach ($p in $untracked) {
    $rel = Normalize-RelPath $p
    if (Matches-AnyPattern $rel $excludePatterns) { continue }
    if (-not (Matches-AnyPattern $rel $includePatterns)) { continue }
    $toAdd += $p
  }

  if ($toAdd.Count -gt 0) {
    if ($DryRun) {
      $toAdd | ForEach-Object { Write-Host "[DRYRUN] git add -- `"$_`"" }
    } else {
      foreach ($p in $toAdd) { git add -- "$p" }
    }
  }

  # 3) Exit if nothing staged
  $staged = (git diff --cached --name-only)
  if (-not $staged) {
    Write-Host "No staged changes; nothing to commit."
    exit 0
  }

  # 4) Commit + Push
  if (-not $Message) { $Message = "chore: scheduled push $(Get-Date -Format 'yyyy-MM-dd HH:mm')" }

  if ($DryRun) {
    Write-Host "[DRYRUN] git commit -m `"$Message`""
    Write-Host "[DRYRUN] git push $Remote $Branch"
  } else {
    git commit -m "$Message"
    git push $Remote $Branch
  }
}
finally {
  Pop-Location
}

