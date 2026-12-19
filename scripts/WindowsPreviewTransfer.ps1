# Windows preview artifact transfer: no token passed on the command line.
function Save-PreviewArchive {
    param(
        [Parameter(Mandatory)] [string] $Repository,
        [Parameter(Mandatory)] [long] $ArtifactId,
        [Parameter(Mandatory)] [string] $Destination
    )
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = (Get-Command gh -CommandType Application -ErrorAction Stop).Source
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($arg in @('api', '--hostname', 'github.com', '-H', 'X-GitHub-Api-Version: 2026-03-10',
                       "repos/$Repository/actions/artifacts/$ArtifactId/zip")) {
        $info.ArgumentList.Add($arg)
    }
    # Keep raw ZIP bytes. A text pipeline or pre-7.4 PowerShell redirection
    # can decode/reencode binary stdout before the digest is checked.
    $file = [IO.File]::Open($Destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    $process = $null
    try {
        $process = [Diagnostics.Process]::Start($info)
        $copy = $process.StandardOutput.BaseStream.CopyToAsync($file)
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(300000)) {
            $process.Kill($true)
            throw 'The preview archive download timed out after five minutes.'
        }
        [void] $copy.GetAwaiter().GetResult()
        $detail = $stderr.GetAwaiter().GetResult()
        if ($process.ExitCode -ne 0) {
            throw "Could not download preview artifact $ArtifactId. $detail"
        }
    } finally {
        if ($null -ne $process) {
            $process.Dispose()
        }
        $file.Dispose()
    }
}
