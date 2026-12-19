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
        # GitHub can expose the run before applying its custom run-name.
        # Keep checking this same run briefly, never pick a different run.
        if ($run.status -in @('queued', 'requested', 'waiting', 'pending') -and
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
$destination = Join-Path $OutputDirectory "$artifact-$RunId"
if (-not (Test-Path -LiteralPath $destination)) {
    $null = New-Item -ItemType Directory -Path $OutputDirectory -Force
    # Download into a new sibling. A partial download cannot masquerade as
    # a ready preview, and a previous intact preview is never overwritten.
    $staging = Join-Path $OutputDirectory ".$artifact-$RunId-$([guid]::NewGuid().ToString('N')).partial"
    Write-Host "Downloading $artifact into $staging"
    $null = Invoke-Gh -Arguments @('run', 'download', [string] $RunId, '--repo', $Repository, '--name', $artifact,
        '--dir', $staging)
    if (-not (Test-Path -LiteralPath (Join-Path $staging 'AnkiMiner.exe') -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $staging 'Launch-AnkiMinerPreview.ps1') -PathType Leaf)) {
        throw "The downloaded artifact is missing the executable or launcher: $staging"
    }
    [IO.Directory]::Move([IO.Path]::GetFullPath($staging), [IO.Path]::GetFullPath($destination))
}
$launcher = Join-Path $destination 'Launch-AnkiMinerPreview.ps1'
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $destination 'AnkiMiner.exe') -PathType Leaf)) {
    throw "Preview directory is incomplete. Use a new -OutputDirectory; nothing was overwritten: $destination"
}
Write-Host "Preview ready: $launcher"
if ($Launch) {
    & $launcher -ExpectedCommit $Commit
}
