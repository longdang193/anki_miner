#Requires -Version 7.0
<#
.SYNOPSIS
Build and download a portable, commit-pinned Windows preview.
.DESCRIPTION
Without -Ref, the current Git branch and exact local HEAD must already be
pushed. With -Ref, GitHub resolves the branch or tag first; -Commit can
require an exact SHA. To resume an existing run, pass -RunId and -Commit
instead of -Ref. No preview is launched unless -Launch is given.
#>
[CmdletBinding()]
param(
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+$')]
    [string] $Repository,
    [string] $Ref,
    [ValidatePattern('^[0-9a-fA-F]{40}$')]
    [string] $Commit,
    [ValidateRange(1, [long]::MaxValue)]
    [long] $RunId,
    [string] $OutputDirectory = (Join-Path $env:LOCALAPPDATA 'AnkiMinerPreviews\builds'),
    [ValidateRange(1, 180)]
    [int] $WaitMinutes = 75,
    [switch] $Launch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$null = Get-Command gh -ErrorAction Stop
. (Join-Path $PSScriptRoot 'WindowsPreviewArtifact.ps1')
. (Join-Path $PSScriptRoot 'WindowsPreviewTransfer.ps1')

function Remove-OwnPreviewStagingDirectory([string] $Parent, [string] $Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        return
    }
    $resolvedParent = (Resolve-Path -LiteralPath $Parent).ProviderPath
    $resolvedStage = (Resolve-Path -LiteralPath $Path).ProviderPath
    $stage = Get-Item -LiteralPath $resolvedStage -Force
    if ([IO.Path]::GetDirectoryName($resolvedStage) -ine $resolvedParent -or
        $stage.Name -notlike '.AnkiMiner-Windows-preview-*.partial' -or
        ($stage.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        Write-Warning "Refusing to clean unexpected preview path: $Path"
        return
    }
    try {
        Remove-Item -LiteralPath $resolvedStage -Recurse -Force -ErrorAction Stop
    } catch {
        Write-Warning "Could not remove incomplete preview staging: $Path"
    }
}

function Invoke-Gh {
    param([string[]] $Arguments, [string] $RequestBody)
    if ($PSBoundParameters.ContainsKey('RequestBody')) {
        $output = $RequestBody | & gh @Arguments
    } else {
        $output = & gh @Arguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub CLI command failed: gh $($Arguments -join ' ')"
    }
    ($output -join [Environment]::NewLine)
}

if (-not $Repository) {
    $Repository = Invoke-Gh -Arguments @('repo', 'view', '--json', 'nameWithOwner', '--jq', '.nameWithOwner')
}
if ($Repository -notmatch '^[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+$') {
    throw 'Specify a GitHub repository as OWNER/REPO.'
}

$endpoint = "repos/$Repository"
$headers = @('--hostname', 'github.com', '-H', 'X-GitHub-Api-Version: 2026-03-10')
$requestId = $null
if ($RunId) {
    if (-not $Commit -or $Ref) {
        throw 'Pass -Commit, not -Ref, when retrieving an existing -RunId.'
    }
} else {
    $localHead = $null
    if (-not $Ref) {
        $Ref = & git branch --show-current
        if ($LASTEXITCODE -ne 0 -or -not $Ref) {
            throw 'Open a branch, or pass a pushed branch or tag with -Ref.'
        }
        $localHead = & git rev-parse --verify HEAD
        if ($LASTEXITCODE -ne 0 -or -not $localHead) {
            throw 'Could not resolve local HEAD.'
        }
    }
    $remoteCommit = Invoke-Gh -Arguments (@('api') + $headers + @(
        "$endpoint/commits/$([uri]::EscapeDataString($Ref))", '--jq', '.sha'
    ))
    if ($remoteCommit -notmatch '^[0-9a-fA-F]{40}$') {
        throw "GitHub did not resolve '$Ref' to a commit."
    }
    if (($localHead -and $remoteCommit -ne $localHead) -or ($Commit -and $remoteCommit -ne $Commit)) {
        throw "'$Ref' does not point to the requested commit on GitHub. Push or select a ref that points to it."
    }
    $Commit = $remoteCommit
    $requestId = [guid]::NewGuid().ToString('N')
    $body = @{
        ref = $Ref
        return_run_details = $true
        inputs = @{
            platforms = 'windows'
            preview = 'true'
            preview_request_id = $requestId
            preview_sha = $Commit
        }
    } | ConvertTo-Json -Depth 4 -Compress
    try {
        $response = Invoke-Gh -Arguments (@('api') + $headers + @(
            '--method', 'POST', "$endpoint/actions/workflows/release.yml/dispatches", '--input', '-'
        )) -RequestBody $body | ConvertFrom-Json
        $RunId = [long] $response.workflow_run_id
        if ($RunId -le 0) {
            throw 'GitHub did not return a workflow run ID.'
        }
    } catch {
        throw "Dispatch could not be confirmed. Before retrying, look for 'Windows preview [$requestId]' in https://github.com/$Repository/actions. $($_.Exception.Message)"
    }
}

$Commit = $Commit.ToLowerInvariant()
$runUrl = "https://github.com/$Repository/actions/runs/$RunId"
Write-Host "Waiting for Windows preview $Commit at $runUrl"
Write-Host "Resume this request with -Repository $Repository -RunId $RunId -Commit $Commit."
$deadline = [DateTime]::UtcNow.AddMinutes($WaitMinutes)
$registrationDeadline = [DateTime]::UtcNow.AddSeconds(60)
while ($true) {
    $run = Invoke-Gh -Arguments (@('api') + $headers + @("$endpoint/actions/runs/$RunId")) | ConvertFrom-Json
    if ([long] $run.id -ne $RunId -or $run.event -ne 'workflow_dispatch' -or
        $run.path -notmatch '^\.github/workflows/release\.yml(?:@.*)?$') {
        throw "Run $RunId is not the requested Windows preview: $runUrl"
    }
    if ($run.head_sha -ne $Commit) {
        throw "The run checked out a different commit ($($run.head_sha), expected $Commit). No artifact was downloaded."
    }
    if ($run.display_title -notmatch '^Windows preview \[[a-zA-Z0-9_-]{0,64}\]$' -or
        ($requestId -and $run.display_title -cne "Windows preview [$requestId]")) {
        # GitHub can expose or start the run before applying its custom run-name.
        # Keep checking this same run briefly, never pick a different run.
        if ($run.status -in @('queued', 'requested', 'waiting', 'pending', 'in_progress') -and
            [DateTime]::UtcNow -lt $registrationDeadline -and [DateTime]::UtcNow -lt $deadline) {
            Start-Sleep -Seconds 3
            continue
        }
        throw "Run $RunId is not the requested Windows preview: $runUrl"
    }
    if ($run.status -eq 'completed') {
        if ($run.conclusion -ne 'success') {
            throw "Windows preview ended with '$($run.conclusion)': $runUrl"
        }
        break
    }
    if ([DateTime]::UtcNow -ge $deadline) {
        throw "The preview is still running. Resume with the printed -RunId, or open $runUrl"
    }
    Start-Sleep -Seconds 15
}

$artifact = "AnkiMiner-Windows-preview-$($Commit.Substring(0, 12))"
$artifactList = Invoke-Gh -Arguments (@('api') + $headers + @(
    "$endpoint/actions/runs/$($RunId)/artifacts?name=$artifact"
)) | ConvertFrom-Json
$matchingArtifacts = @($artifactList.artifacts | Where-Object { $_.name -ceq $artifact -and -not $_.expired })
if ($matchingArtifacts.Count -ne 1 -or $matchingArtifacts[0].digest -notmatch '^sha256:[0-9a-f]{64}$') {
    throw "Expected one unexpired preview ZIP with a GitHub SHA-256 digest: $runUrl"
}
$artifactId = [long] $matchingArtifacts[0].id
if ($artifactId -le 0) {
    throw "GitHub returned an invalid preview artifact ID: $runUrl"
}
$digest = $matchingArtifacts[0].digest
$null = New-Item -ItemType Directory -Path $OutputDirectory -Force
$OutputDirectory = (Resolve-Path -LiteralPath $OutputDirectory).ProviderPath
$archive = Join-Path $OutputDirectory ".$artifact-$RunId-$artifactId.zip"
if (-not (Test-Path -LiteralPath $archive)) {
    $partial = Join-Path $OutputDirectory ".$artifact-$RunId-$([guid]::NewGuid().ToString('N')).zip.partial"
    Write-Host "Downloading and verifying $artifact"
    try {
        Save-PreviewArchive -Repository $Repository -ArtifactId $artifactId -Destination $partial
        Assert-PreviewArchive -ArchivePath $partial -ExpectedDigest $digest
        [IO.File]::Move($partial, $archive)
    } finally {
        if (Test-Path -LiteralPath $partial -PathType Leaf) {
            Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        }
    }
} else {
    # Never use an altered archive as a local authority.
    Assert-PreviewArchive -ArchivePath $archive -ExpectedDigest $digest
}

$destination = Join-Path $OutputDirectory "$artifact-$RunId"
if (-not (Test-Path -LiteralPath $destination)) {
    # Extract only after checking the exact GitHub archive. A failed transfer
    # or extraction cannot masquerade as an existing ready preview.
    $staging = Join-Path $OutputDirectory ".$artifact-$RunId-$([guid]::NewGuid().ToString('N')).partial"
    try {
        $null = New-Item -ItemType Directory -Path $staging
        Expand-PreviewArchive -ArchivePath $archive -Directory $staging
        Confirm-PreviewDirectory -ArchivePath $archive -Directory $staging
        [IO.Directory]::Move($staging, $destination)
    } finally {
        Remove-OwnPreviewStagingDirectory -Parent $OutputDirectory -Path $staging
    }
} else {
    # Don't execute a launcher from a previously extracted, user-modifiable
    # directory unless it and its runtime still match the trusted archive.
    Confirm-PreviewDirectory -ArchivePath $archive -Directory $destination
}
$launcher = Join-Path $destination 'Launch-AnkiMinerPreview.ps1'
Write-Host "Preview ready: $launcher"
if ($Launch) {
    & $launcher -ExpectedCommit $Commit
}
