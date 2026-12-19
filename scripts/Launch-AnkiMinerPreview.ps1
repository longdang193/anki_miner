# Run this script from the extracted Windows preview folder; no installer is used.
[CmdletBinding()]
param(
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string] $VerifyCommit,
    [ValidatePattern('^[0-9a-f]{40}$')]
    [string] $ExpectedCommit
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$executable = Join-Path $PSScriptRoot 'AnkiMiner.exe'
if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw 'AnkiMiner.exe is missing. Extract the entire preview archive before running the launcher.'
}

$localData = $env:LOCALAPPDATA
if ([string]::IsNullOrWhiteSpace($localData)) {
    $localData = [Environment]::GetFolderPath('LocalApplicationData')
}
if ([string]::IsNullOrWhiteSpace($localData) -or -not [IO.Path]::IsPathRooted($localData)) {
    throw 'No absolute Windows LocalAppData path is available for the preview profile.'
}
$previewHome = Join-Path $localData 'Anki Miner Preview\profile'

function New-PreviewStartInfo {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = $executable
    $info.WorkingDirectory = $PSScriptRoot
    $info.UseShellExecute = $false
    $info.EnvironmentVariables['LOCALAPPDATA'] = $localData
    $info.EnvironmentVariables['ANKI_MINER_HOME'] = $previewHome
    return $info
}

# Check the actual binary, not a removable sidecar. Redirect the windowed
# build's OS stdout handle so this works with Windows PowerShell as well.
$verify = New-PreviewStartInfo
$verify.Arguments = '--preview-commit'
$verify.RedirectStandardOutput = $true
$verify.CreateNoWindow = $true
$probe = [Diagnostics.Process]::Start($verify)
try {
    $result = $probe.StandardOutput.ReadToEndAsync()
    if (-not $probe.WaitForExit(30000)) {
        $probe.Kill()
        throw 'The preview build identity check timed out.'
    }
    $commit = $result.GetAwaiter().GetResult().Trim()
    if ($probe.ExitCode -ne 0 -or $commit -cnotmatch '^[0-9a-f]{40}$') {
        throw 'This executable did not report a preview commit. Use the complete matching preview archive.'
    }
} finally {
    $probe.Dispose()
}

# VerifyCommit is a metadata-only smoke. ExpectedCommit pins a normal launch
# to the selected artifact, even if a different binary shares its version.
foreach ($expected in @($VerifyCommit, $ExpectedCommit)) {
    if ($expected -and $commit -cne $expected.ToLowerInvariant()) {
        throw "Expected preview commit $expected, but the executable reports $commit."
    }
}
if ($PSBoundParameters.ContainsKey('VerifyCommit')) {
    Write-Output $commit
    return
}

$launch = New-PreviewStartInfo
$app = [Diagnostics.Process]::Start($launch)
$app.Dispose()
