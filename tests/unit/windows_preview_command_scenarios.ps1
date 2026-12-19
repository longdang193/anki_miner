#Requires -Version 7.0
param(
    [Parameter(Mandatory)] [string] $Root
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$scriptUnderTest = Join-Path $PSScriptRoot '../../scripts/Get-AnkiMinerWindowsPreview.ps1'
$global:PreviewCommandFixture = @{
    commit = 'aa1234567890' + ('a' * 28)
    fakeHead = 'aa1234567890' + ('a' * 28)
    requested = $null
    events = [System.Collections.Generic.List[string]]::new()
    dispatchReplies = $true
    runConclusion = 'success'
    previewTitle = $true
    scratch = $Root
    runStatus = 'completed'
    pendingTitleOnce = $true
}

function Assert-True([bool] $Test, [string] $Message) {
    if (-not $Test) {
        throw $Message
    }
}
function Expect-Failure([scriptblock] $Action, [string] $Expected) {
    try {
        & $Action
    } catch {
        Assert-True ($_.Exception.Message.Contains($Expected)) "Unexpected failure: $($_.Exception.Message)"
        return
    }
    throw "Expected a failure containing '$Expected'."
}
function Start-Sleep { param([int] $Seconds) }
function gh {
    $request = @($args)
    $global:LASTEXITCODE = 0
    $global:PreviewCommandFixture.events.Add(($request -join ' '))
    if ($request -contains '--method') {
        $global:PreviewCommandFixture.requested = ($input -join '') | ConvertFrom-Json
        if ($global:PreviewCommandFixture.dispatchReplies) {
            '{"workflow_run_id":123,"html_url":"https://github.com/owner/anki_miner/actions/runs/123"}'
        }
        return
    }
    if ($request[0] -eq 'api' -and ($request -join ' ').Contains('/commits/')) {
        return $global:PreviewCommandFixture.commit
    }
    if ($request[0] -eq 'api' -and ($request -join ' ').Contains('/actions/runs/123')) {
        $title = if ($global:PreviewCommandFixture.previewTitle) {
            $marker = if ($global:PreviewCommandFixture.requested) { $global:PreviewCommandFixture.requested.inputs.preview_request_id } else { 'b' * 32 }
            "Windows preview [$marker]"
        } else {
            'Regular dry-run'
        }
        $status = $global:PreviewCommandFixture.runStatus
        if ($global:PreviewCommandFixture.pendingTitleOnce) {
            $global:PreviewCommandFixture.pendingTitleOnce = $false
            $title = 'Build Executables'
            $status = 'queued'
        }
        return @{
            id = 123
            head_sha = $global:PreviewCommandFixture.fakeHead
            status = $status
            event = 'workflow_dispatch'
            conclusion = $global:PreviewCommandFixture.runConclusion
            path = '.github/workflows/release.yml'
            display_title = $title
        } | ConvertTo-Json -Compress
    }
    if ($request[0] -eq 'run' -and $request[1] -eq 'download') {
        $target = $request[[array]::IndexOf($request, '--dir') + 1]
        $null = New-Item -ItemType Directory -Path $target -Force
        Set-Content -LiteralPath (Join-Path $target 'AnkiMiner.exe') -Value 'offline stub'
        $stubLauncher = @(
            'param([string] $ExpectedCommit)',
            'if ($ExpectedCommit -ne $global:PreviewCommandFixture.commit) { throw "Launch must check the expected commit." }',
            'Set-Content -LiteralPath (Join-Path $PSScriptRoot "launched.txt") -Value $ExpectedCommit'
        )
        Set-Content -LiteralPath (Join-Path $target 'Launch-AnkiMinerPreview.ps1') -Value $stubLauncher
        return
    }
    throw "Unexpected GitHub CLI call: $request"
}

$normal = Join-Path $global:PreviewCommandFixture.scratch 'normal'
& $scriptUnderTest -Repository owner/anki_miner -Ref 'topic/test' -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal
Assert-True ($global:PreviewCommandFixture.requested.ref -eq 'topic/test') 'Wrong ref dispatched.'
Assert-True ($global:PreviewCommandFixture.requested.return_run_details -eq $true) 'Must request a run ID from the dispatch response.'
Assert-True ($global:PreviewCommandFixture.requested.inputs.preview_sha -eq $global:PreviewCommandFixture.commit) 'Must pass the full pinned SHA.'
Assert-True ($global:PreviewCommandFixture.requested.inputs.preview -eq 'true') 'Stable release build must not be used.'
Assert-True ($global:PreviewCommandFixture.requested.inputs.platforms -eq 'windows') 'Preview must be Windows only.'
Assert-True ($global:PreviewCommandFixture.requested.inputs.preview_request_id -match '^[a-f0-9]{32}$') 'Missing unique run marker.'
Assert-True ($global:PreviewCommandFixture.events[-1] -like 'run download 123 *AnkiMiner-Windows-preview-aa1234567890*') 'Wrong run or artifact downloaded.'
Assert-True (@($global:PreviewCommandFixture.events | Where-Object { $_ -like '*actions/runs/123' }).Count -eq 2) 'Should wait for the same run to receive its custom title.'
Assert-True (Test-Path -LiteralPath (Join-Path $normal 'AnkiMiner-Windows-preview-aa1234567890-123/Launch-AnkiMinerPreview.ps1')) 'Expected complete artifact.'

$global:PreviewCommandFixture.events.Clear()
$global:PreviewCommandFixture.requested = $null
& $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal
Assert-True ($global:PreviewCommandFixture.events.Count -eq 1) 'Retrieving an existing local run must not dispatch or download again.'

$launchMarker = Join-Path $normal 'AnkiMiner-Windows-preview-aa1234567890-123/launched.txt'
Assert-True (-not (Test-Path -LiteralPath $launchMarker)) 'Launching must be opt-in.'
& $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal -Launch
Assert-True ((Get-Content -LiteralPath $launchMarker) -eq $global:PreviewCommandFixture.commit) 'Launch must pin the downloaded executable.'

$global:PreviewCommandFixture.events.Clear()
$global:PreviewCommandFixture.fakeHead = 'f' * 40
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $global:PreviewCommandFixture.scratch
} 'different commit'
Assert-True ($global:PreviewCommandFixture.events.Count -eq 1) 'A mismatched SHA must never be downloaded.'
$global:PreviewCommandFixture.fakeHead = $global:PreviewCommandFixture.commit

$global:PreviewCommandFixture.events.Clear()
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -Ref 'topic/test' -Commit ('f' * 40) -OutputDirectory $global:PreviewCommandFixture.scratch
} 'does not point to the requested commit'
Assert-True ($global:PreviewCommandFixture.events.Count -eq 1) 'A mismatched ref must never be dispatched.'

$global:PreviewCommandFixture.runConclusion = 'failure'
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $global:PreviewCommandFixture.scratch
} "ended with 'failure'"
$global:PreviewCommandFixture.runConclusion = 'success'

$global:PreviewCommandFixture.previewTitle = $false
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $global:PreviewCommandFixture.scratch
} 'not the requested Windows preview'
$global:PreviewCommandFixture.previewTitle = $true

$global:PreviewCommandFixture.events.Clear()
$global:PreviewCommandFixture.dispatchReplies = $false
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -Ref 'topic/test' -Commit $global:PreviewCommandFixture.commit -OutputDirectory $global:PreviewCommandFixture.scratch
} 'Dispatch could not be confirmed'
Assert-True ($global:PreviewCommandFixture.events.Count -eq 2) 'Ambiguous dispatch must not trigger a retry or download.'

Write-Host 'Windows preview command scenarios passed.'
