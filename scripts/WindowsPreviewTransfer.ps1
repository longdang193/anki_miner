# Windows preview artifact transfer: no token passed on the command line.
function Copy-PreviewArchiveProcess {
    param(
        [Parameter(Mandatory)] [Diagnostics.ProcessStartInfo] $ProcessInfo,
        [Parameter(Mandatory)] [string] $Destination,
        [long] $MaxBytes = $script:PreviewMaxCompressedBytes,
        [timespan] $Timeout = [timespan]::FromMinutes(5)
    )

    $file = [IO.File]::Open($Destination, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    $process = $null
    $complete = $false
    try {
        $clock = [Diagnostics.Stopwatch]::StartNew()
        $process = [Diagnostics.Process]::Start($ProcessInfo)
        $stdout = $process.StandardOutput.BaseStream
        $buffer = [byte[]]::new(65536)
        $downloaded = 0L
        while ($true) {
            # Carry one deadline through all reads and the final exit. A process
            # that keeps the pipe open or trickles bytes cannot reset it.
            $remaining = $Timeout - $clock.Elapsed
            if ($remaining -le [timespan]::Zero) { throw "The preview archive download timed out (limit $($Timeout.TotalSeconds) seconds)." }
            # Read one byte beyond the limit only to distinguish EOF from overflow.
            $nextRead = [int] [Math]::Min([long] $buffer.Length, $MaxBytes - $downloaded + 1)
            $read = $stdout.ReadAsync($buffer, 0, $nextRead)
            if (-not $read.Wait($remaining)) { throw "The preview archive download timed out (limit $($Timeout.TotalSeconds) seconds)." }
            $count = $read.GetAwaiter().GetResult()
            if ($count -eq 0) { break }
            $downloaded += $count
            if ($downloaded -gt $MaxBytes) {
                throw "The preview ZIP exceeds the download size limit ($MaxBytes bytes)."
            }
            $file.Write($buffer, 0, $count)
        }
        $remaining = $Timeout - $clock.Elapsed
        if ($remaining -le [timespan]::Zero -or -not $process.WaitForExit([int] [Math]::Ceiling($remaining.TotalMilliseconds))) {
            throw "The preview archive download timed out (limit $($Timeout.TotalSeconds) seconds)."
        }
        if ($process.ExitCode -ne 0) { throw "GitHub CLI preview download failed (exit $($process.ExitCode))." }
        $file.Flush()
        $complete = $true
    } finally {
        if ($null -ne $process) {
            if (-not $complete) {
                try {
                    if (-not $process.HasExited) { $process.Kill($true) }
                } catch { Write-Warning 'Could not stop the preview download process.' }
            }
            $process.Dispose()
        }
        $file.Dispose()
        if (-not $complete) {
            try { [IO.File]::Delete($Destination) }
            catch { Write-Warning "Could not remove incomplete preview download: $Destination" }
        }
    }
}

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
    # Inherit stderr instead of buffering it or leaving a second pipe that can stall.
    foreach ($arg in @('api', '--hostname', 'github.com', '-H', 'X-GitHub-Api-Version: 2026-03-10',
                       "repos/$Repository/actions/artifacts/$ArtifactId/zip")) {
        $info.ArgumentList.Add($arg)
    }
    # Keep raw ZIP bytes; older PowerShell redirection decodes native stdout.
    Copy-PreviewArchiveProcess -ProcessInfo $info -Destination $Destination
}
