#Requires -Version 7.0
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot '../../scripts/WindowsPreviewArtifact.ps1')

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

$root = Join-Path ([IO.Path]::GetTempPath()) "preview-artifact-tests-$([guid]::NewGuid().ToString('N'))"
$null = New-Item -Type Directory -Path $root
$files = @('AnkiMiner.exe', 'Launch-AnkiMinerPreview.ps1', '_internal/required.dll')
$zip = Join-Path $root good.zip
$digest = New-TestZip $zip $files
Assert-PreviewArchive -ArchivePath $zip -ExpectedDigest $digest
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
[IO.Compression.ZipFile]::ExtractToDirectory($zip, $directory)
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
