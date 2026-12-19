#Requires -Version 7.0
param([Parameter(Mandatory)] [string] $Root)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '../../scripts/WindowsPreviewArtifact.ps1')
. (Join-Path $PSScriptRoot '../../scripts/WindowsPreviewTransfer.ps1')

function New-TestZip {
    param([string] $Path, [string[]] $Entries)
    $archive = [IO.Compression.ZipFile]::Open($Path, [IO.Compression.ZipArchiveMode]::Create)
    try {
        foreach ($name in $Entries) {
            $entry = $archive.CreateEntry($name)
            if (-not $name.EndsWith('/')) {
                $writer = [IO.StreamWriter]::new($entry.Open())
                try { $writer.Write('123') }
                finally { $writer.Dispose() }
            }
        }
    } finally { $archive.Dispose() }
    'sha256:' + (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
}

function Assert-ThrowsLike {
    param([scriptblock] $Action, [string] $Message)
    try { & $Action }
    catch {
        if ($_.Exception.Message -like $Message) { return }
        throw
    }
    throw "Expected an error matching $Message"
}


$null = New-Item -Type Directory -Path $root
$files = @('AnkiMiner.exe', 'Launch-AnkiMinerPreview.ps1', '_internal/required.dll')
$zip = Join-Path $root good.zip
$digest = New-TestZip $zip $files
Assert-PreviewArchive -ArchivePath $zip -ExpectedDigest $digest
$maxCompressed = $script:PreviewMaxCompressedBytes
$script:PreviewMaxCompressedBytes = 1
try { Assert-ThrowsLike { Assert-PreviewArchive $zip $digest } '*compressed size limit*' }
finally { $script:PreviewMaxCompressedBytes = $maxCompressed }
$archive = [IO.Compression.ZipFile]::OpenRead($zip)
try {
    Assert-ThrowsLike { Get-PreviewArchiveInventory -Archive $archive -MaxEntries 2 } '*too many entries*'
    Assert-ThrowsLike { Get-PreviewArchiveInventory -Archive $archive -MaxExpandedBytes 8 } '*total expanded size limit*'
    Assert-ThrowsLike { Get-PreviewArchiveInventory -Archive $archive -MaxEntryBytes 2 } '*entry exceeds its size limit*'
} finally { $archive.Dispose() }
Assert-ThrowsLike { Assert-PreviewArchive $zip ('0' * 64) } '*does not match*'
Assert-ThrowsLike { Assert-PreviewArchive $zip 'missing' } '*valid SHA-256*'
foreach ($name in @('../outside', '/outside', '_internal\\escape', '_internal/t.dll:evil',
        '_internal/nul .dll', '_internal/trailing.')) {
    $unsafe = Join-Path $root "unsafe-$([guid]::NewGuid()).zip"
    $unsafeDigest = New-TestZip $unsafe ($files + $name)
    Assert-ThrowsLike { Assert-PreviewArchive $unsafe $unsafeDigest } '*Unsafe preview ZIP*'
}
$duplicate = Join-Path $root duplicate.zip
$duplicateDigest = New-TestZip $duplicate ($files + 'ankiminer.exe')
Assert-ThrowsLike { Assert-PreviewArchive $duplicate $duplicateDigest } '*Duplicate preview ZIP*'
$conflict = Join-Path $root conflict.zip
$conflictDigest = New-TestZip $conflict ($files + '_internal')
Assert-ThrowsLike { Assert-PreviewArchive $conflict $conflictDigest } '*Conflicting file and directory*'
$missing = Join-Path $root missing.zip
$missingDigest = New-TestZip $missing $files[0..1]
Assert-ThrowsLike { Assert-PreviewArchive $missing $missingDigest } '*missing the executable, launcher, or _internal*'

$directory = Join-Path $root extracted
$null = New-Item -ItemType Directory -Path $directory
Expand-PreviewArchive -ArchivePath $zip -Directory $directory
Confirm-PreviewDirectory -ArchivePath $zip -Directory $directory
$launcher = Join-Path $directory 'Launch-AnkiMinerPreview.ps1'
[IO.File]::WriteAllText($launcher, '124')
Assert-ThrowsLike { Confirm-PreviewDirectory $zip $directory } '*file differs*Launch-AnkiMinerPreview.ps1*'
[IO.File]::WriteAllText($launcher, '123')
$extra = Join-Path $directory 'Unexpected.dll'
[IO.File]::WriteAllText($extra, 'dummy')
Assert-ThrowsLike { Confirm-PreviewDirectory $zip $directory } '*Unexpected file*Unexpected.dll*'
Remove-Item -LiteralPath $extra
Remove-Item -LiteralPath (Join-Path $directory '_internal/required.dll')
Assert-ThrowsLike { Confirm-PreviewDirectory $zip $directory } '*missing expected files*'

function New-TestProcess([string] $Command) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = (Get-Process -Id $PID).Path
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    foreach ($arg in @('-NoProfile', '-NonInteractive', '-Command', $Command)) {
        $info.ArgumentList.Add($arg)
    }
    return $info
}

$destination = Join-Path $root 'transfer.partial'
$binaryOutput = New-TestProcess '$raw = [Console]::OpenStandardOutput(); $raw.Write([byte[]]@(0,128,255,1), 0, 4)'
Copy-PreviewArchiveProcess -ProcessInfo $binaryOutput -Destination $destination -MaxBytes 4
if ([BitConverter]::ToString([IO.File]::ReadAllBytes($destination)) -ne '00-80-FF-01') {
    throw 'The preview transfer did not preserve the raw bytes.'
}
Remove-Item -LiteralPath $destination
Assert-ThrowsLike {
    Copy-PreviewArchiveProcess -ProcessInfo $binaryOutput -Destination $destination -MaxBytes 3
} '*download size limit*'
if (Test-Path -LiteralPath $destination) { throw 'Oversized transfer left its partial file.' }

$pidFile = Join-Path $root 'stalled-process.pid'
$stalledOutput = New-TestProcess '[IO.File]::WriteAllText($env:PREVIEW_TEST_PID_PATH, "$PID"); [Console]::Write("partial"); Start-Sleep -Seconds 30'
$stalledOutput.Environment['PREVIEW_TEST_PID_PATH'] = $pidFile
$watch = [Diagnostics.Stopwatch]::StartNew()
Assert-ThrowsLike {
    Copy-PreviewArchiveProcess -ProcessInfo $stalledOutput -Destination $destination -Timeout ([timespan]::FromSeconds(5))
} '*download timed out*'
if ($watch.Elapsed.TotalSeconds -ge 15) { throw 'Stalled process did not stop promptly.' }
if (Test-Path -LiteralPath $destination) { throw 'Timed-out transfer left its partial file.' }

$stalledPid = [int] [IO.File]::ReadAllText($pidFile)
$stalledProcess = Get-Process -Id $stalledPid -ErrorAction SilentlyContinue
if ($null -ne $stalledProcess -and -not $stalledProcess.WaitForExit(2000)) {
    throw 'The stalled preview download process is still running.'
}
