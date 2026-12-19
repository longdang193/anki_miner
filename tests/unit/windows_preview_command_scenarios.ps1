#Requires -Version 7.0
param(
    [Parameter(Mandatory)] [string] $Root
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$sourceScripts = Join-Path $PSScriptRoot '../../scripts'
$scriptSandbox = Join-Path $Root 'scripts'
$null = New-Item -ItemType Directory -Path $scriptSandbox
foreach ($file in @('Get-AnkiMinerWindowsPreview.ps1', 'WindowsPreviewArtifact.ps1')) {
    Copy-Item -LiteralPath (Join-Path $sourceScripts $file) -Destination (Join-Path $scriptSandbox $file)
}
$scriptUnderTest = Join-Path $scriptSandbox 'Get-AnkiMinerWindowsPreview.ps1'
# Define only the transfer boundary as an offline stub. The real script,
# digest check, ZIP extraction, and local tree verification run unchanged.
$fakeTransfer = @'
function Save-PreviewArchive {
    param([string] $Repository, [long] $ArtifactId, [string] $Destination)
    $global:PreviewCommandFixture.events.Add("download $ArtifactId")
    if ($global:PreviewCommandFixture.transferFails) {
        Set-Content -LiteralPath $Destination -Value "partial response"
        throw "simulated interrupted transfer"
    }
    Copy-Item -LiteralPath $global:PreviewCommandFixture.archive -Destination $Destination
}
'@
Set-Content -LiteralPath (Join-Path $scriptSandbox 'WindowsPreviewTransfer.ps1') -Value $fakeTransfer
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
    pendingTitleStatuses = [System.Collections.Generic.Queue[string]]::new()
    transferFails = $false
    archive = Join-Path $Root 'test-artifact.zip'
    digest = ''
}

$global:PreviewCommandFixture.pendingTitleStatuses.Enqueue('queued')
$global:PreviewCommandFixture.pendingTitleStatuses.Enqueue('in_progress')

$fixture = Join-Path $Root 'app'
$null = New-Item -ItemType Directory -Path (Join-Path $fixture '_internal') -Force
Set-Content -LiteralPath (Join-Path $fixture 'AnkiMiner.exe') -Value 'offline stub'
Set-Content -LiteralPath (Join-Path $fixture '_internal/runtime.txt') -Value 'test runtime'
$launchMarker = Join-Path $Root 'launched.txt'
$stubLauncher = @(
    'param([string] $ExpectedCommit)',
    'if ($ExpectedCommit -ne $global:PreviewCommandFixture.commit) { throw "Launch must check the expected commit." }',
    'Set-Content -LiteralPath (Join-Path $global:PreviewCommandFixture.scratch "launched.txt") -Value $ExpectedCommit'
)
Set-Content -LiteralPath (Join-Path $fixture 'Launch-AnkiMinerPreview.ps1') -Value $stubLauncher
[IO.Compression.ZipFile]::CreateFromDirectory($fixture, $global:PreviewCommandFixture.archive)
$global:PreviewCommandFixture.digest = 'sha256:' + (Get-FileHash -LiteralPath $global:PreviewCommandFixture.archive).Hash.ToLowerInvariant()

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
    if ($request[0] -eq 'api' -and ($request -join ' ').Contains('/artifacts?name=')) {
        return @{
            artifacts = @(@{
                id = 456
                name = 'AnkiMiner-Windows-preview-aa1234567890'
                expired = $false
                digest = $global:PreviewCommandFixture.digest
            })
        } | ConvertTo-Json -Depth 4 -Compress
    }
    if ($request[0] -eq 'api' -and ($request -join ' ').Contains('/actions/runs/123')) {
        $title = if ($global:PreviewCommandFixture.previewTitle) {
            $marker = if ($global:PreviewCommandFixture.requested) { $global:PreviewCommandFixture.requested.inputs.preview_request_id } else { 'b' * 32 }
            "Windows preview [$marker]"
        } else {
            'Regular dry-run'
        }
        $status = $global:PreviewCommandFixture.runStatus
        if ($global:PreviewCommandFixture.pendingTitleStatuses.Count -gt 0) {
            $title = 'Build Executables'
            $status = $global:PreviewCommandFixture.pendingTitleStatuses.Dequeue()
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
Assert-True ($global:PreviewCommandFixture.events[-1] -ceq 'download 456') 'Wrong run artifact downloaded.'
Assert-True (@($global:PreviewCommandFixture.events | Where-Object { $_ -like '*actions/runs/123' }).Count -eq 3) 'Should wait for the same queued or in-progress run to receive its custom title.'
Assert-True (@($global:PreviewCommandFixture.events | Where-Object { $_ -like '*dispatches*' }).Count -eq 1) 'A delayed title must not cause another dispatch.'
Assert-True (Test-Path -LiteralPath (Join-Path $normal 'AnkiMiner-Windows-preview-aa1234567890-123/Launch-AnkiMinerPreview.ps1')) 'Expected complete artifact.'

$global:PreviewCommandFixture.events.Clear()
$global:PreviewCommandFixture.requested = $null
& $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal
Assert-True ($global:PreviewCommandFixture.events.Count -eq 2) 'Retrieving an existing local run must not dispatch or download again.'

Assert-True (-not (Test-Path -LiteralPath $launchMarker)) 'Launching must be opt-in.'
& $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal -Launch
Assert-True ((Get-Content -LiteralPath $launchMarker) -eq $global:PreviewCommandFixture.commit) 'Launch must pin the downloaded executable.'

$global:PreviewCommandFixture.events.Clear()
$global:PreviewCommandFixture.fakeHead = 'f' * 40
$global:PreviewCommandFixture.pendingTitleStatuses.Enqueue('in_progress')
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $global:PreviewCommandFixture.scratch
} 'different commit'
Assert-True ($global:PreviewCommandFixture.events.Count -eq 1) 'A SHA mismatch must stop before any title retry or download.'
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

$tampered = Join-Path $normal 'AnkiMiner-Windows-preview-aa1234567890-123/Launch-AnkiMinerPreview.ps1'
Set-Content -LiteralPath $tampered -Value 'throw "Tampered launcher must never run"'
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $normal -Launch
} 'Launch-AnkiMinerPreview.ps1'

$failureRoot = Join-Path $Root 'transfer-failure'
$global:PreviewCommandFixture.transferFails = $true
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $failureRoot
} 'simulated interrupted transfer'
Assert-True (@(Get-ChildItem -LiteralPath $failureRoot -Force).Count -eq 0) 'Interrupted transfer left files behind.'
$global:PreviewCommandFixture.transferFails = $false

$incompleteRoot = Join-Path $Root 'incomplete'
$missingLauncherFixture = Join-Path $Root 'bad-app'
$null = New-Item -ItemType Directory -Path (Join-Path $missingLauncherFixture '_internal') -Force
Set-Content -LiteralPath (Join-Path $missingLauncherFixture 'AnkiMiner.exe') -Value 'offline stub'
Set-Content -LiteralPath (Join-Path $missingLauncherFixture '_internal/runtime.txt') -Value 'test runtime'
$global:PreviewCommandFixture.archive = Join-Path $Root 'incomplete.zip'
[IO.Compression.ZipFile]::CreateFromDirectory($missingLauncherFixture, $global:PreviewCommandFixture.archive)
$global:PreviewCommandFixture.digest = 'sha256:' + (Get-FileHash -LiteralPath $global:PreviewCommandFixture.archive).Hash.ToLowerInvariant()
Expect-Failure {
    & $scriptUnderTest -Repository owner/anki_miner -RunId 123 -Commit $global:PreviewCommandFixture.commit -OutputDirectory $incompleteRoot
} 'missing the executable, launcher, or _internal runtime files'
Assert-True (@(Get-ChildItem -LiteralPath $incompleteRoot -Force).Count -eq 0) 'Incomplete archive must not leave staged or promoted files.'

Write-Host 'Windows preview command scenarios passed.'
