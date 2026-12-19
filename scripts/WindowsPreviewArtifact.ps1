# Helpers for authenticating a portable preview before any of its code is run.
# A representative build was 317 MiB compressed, 880 MiB expanded, 683 entries,
# with a largest file under 180 MiB. Keep several times that growth headroom.
$script:PreviewMaxCompressedBytes = 1GB
$script:PreviewMaxExpandedBytes = 4GB
$script:PreviewMaxEntryBytes = 1GB
$script:PreviewMaxEntries = 10000
function Get-PreviewArchiveInventory {
    param(
        [Parameter(Mandatory)] [System.IO.Compression.ZipArchive] $Archive,
        [int] $MaxEntries = $script:PreviewMaxEntries,
        [long] $MaxExpandedBytes = $script:PreviewMaxExpandedBytes,
        [long] $MaxEntryBytes = $script:PreviewMaxEntryBytes
    )

    if ($Archive.Entries.Count -gt $MaxEntries) { throw "Preview ZIP has too many entries (limit $MaxEntries)." }
    $totalBytes = 0L

    $files = [System.Collections.Generic.Dictionary[string, System.IO.Compression.ZipArchiveEntry]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    $directories = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $explicitEntries = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $hasRuntimeFile = $false
    foreach ($entry in $Archive.Entries) {
        $name = $entry.FullName
        if ($entry.Length -lt 0 -or $entry.Length -gt $MaxEntryBytes) {
            throw "Preview ZIP entry exceeds its size limit ($MaxEntryBytes bytes): $name"
        }
        $totalBytes += $entry.Length
        if ($totalBytes -gt $MaxExpandedBytes) {
            throw "Preview ZIP exceeds the total expanded size limit ($MaxExpandedBytes bytes)."
        }
        $isDirectory = $name.EndsWith('/', [StringComparison]::Ordinal)
        $relative = if ($isDirectory) { $name.Substring(0, $name.Length - 1) } else { $name }
        $parts = $relative.Split('/')
        foreach ($part in $parts) {
            # Reject paths Windows could redirect or normalize to a different file.
            if (-not $part -or $part -match '[\\:*?"<>|\x00-\x1f]|[ .]$' -or
                $part -match '^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³]) *(?:\.|$)') {
                throw "Unsafe preview ZIP entry path: $name"
            }
        }
        if (($entry.ExternalAttributes -band 0x400) -or
            ((($entry.ExternalAttributes -shr 16) -band 0xf000) -eq 0xa000)) {
            throw "Linked preview ZIP entry is not allowed: $name"
        }
        if (-not $explicitEntries.Add($relative)) {
            throw "Duplicate preview ZIP entry: $name"
        }
        $parent = ''
        for ($i = 0; $i -lt $parts.Length - 1; $i++) {
            $parent += $parts[$i]
            $null = $directories.Add($parent)
            $parent += '/'
        }
        if ($isDirectory) {
            if ($entry.Length -ne 0) { throw "Preview ZIP directory has file data: $name" }
            $null = $directories.Add($relative)
        } else {
            $files.Add($relative, $entry)
            if ($relative.StartsWith('_internal/', [StringComparison]::OrdinalIgnoreCase)) {
                $hasRuntimeFile = $true
            }
        }
    }
    foreach ($path in $files.Keys) {
        if ($directories.Contains($path)) { throw "Conflicting file and directory in preview ZIP: $path" }
    }
    if (-not $files.ContainsKey('AnkiMiner.exe') -or
        -not $files.ContainsKey('Launch-AnkiMinerPreview.ps1') -or -not $hasRuntimeFile) {
        throw 'Preview ZIP is missing the executable, launcher, or _internal runtime files.'
    }
    return @{ Files = $files; Directories = $directories }
}

function Assert-PreviewArchive {
    param(
        [Parameter(Mandatory)] [string] $ArchivePath,
        [Parameter(Mandatory)] [string] $ExpectedDigest
    )

    if ($ExpectedDigest -notmatch '^(?:sha256:)?([a-fA-F0-9]{64})$') {
        throw 'GitHub did not provide a valid SHA-256 digest for the preview ZIP.'
    }
    $expectedHash = $Matches[1]
    $archiveItem = Get-Item -LiteralPath $ArchivePath -Force -ErrorAction Stop
    if ($archiveItem.PSIsContainer -or ($archiveItem.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Preview ZIP is not a regular file: $ArchivePath"
    }
    $stream = [IO.File]::OpenRead($archiveItem.FullName)
    try {
        if ($stream.Length -gt $script:PreviewMaxCompressedBytes) {
            throw "Preview ZIP exceeds the compressed size limit ($script:PreviewMaxCompressedBytes bytes)."
        }
        $actualHash = (Get-FileHash -InputStream $stream -Algorithm SHA256 -ErrorAction Stop).Hash
        if ($actualHash -ne $expectedHash) { throw 'Preview ZIP does not match the SHA-256 digest from GitHub.' }
        $stream.Position = 0
        $archive = [System.IO.Compression.ZipArchive]::new(
            $stream, [System.IO.Compression.ZipArchiveMode]::Read, $true)
        try { $null = Get-PreviewArchiveInventory -Archive $archive }
        finally { $archive.Dispose() }
    } finally { $stream.Dispose() }
}

# Bound actual decompression to the lengths checked in the ZIP inventory.
function Read-PreviewArchiveEntry {
    param(
        [Parameter(Mandatory)] [IO.Compression.ZipArchiveEntry] $Entry,
        [Parameter(Mandatory)] [byte[]] $Buffer,
        [IO.Stream] $OutputStream
    )

    $remaining = $Entry.Length
    $inputStream = $Entry.Open()
    $hash = $null
    try {
        if ($null -eq $OutputStream) {
            $hash = [Security.Cryptography.IncrementalHash]::CreateHash(
                [Security.Cryptography.HashAlgorithmName]::SHA256)
        }
        while ($true) {
            $nextRead = [int] [Math]::Min([long] $Buffer.Length, $remaining + 1)
            $count = $inputStream.Read($Buffer, 0, $nextRead)
            if ($count -eq 0) { break }
            if ($count -gt $remaining) { throw "Preview ZIP entry exceeded its declared length: $($Entry.FullName)" }
            $remaining -= $count
            if ($null -ne $OutputStream) { $OutputStream.Write($Buffer, 0, $count) }
            else { $hash.AppendData($Buffer, 0, $count) }
        }
        if ($remaining -ne 0) { throw "Preview ZIP entry did not match its declared length: $($Entry.FullName)" }
        if ($null -ne $hash) { return [BitConverter]::ToString($hash.GetHashAndReset()).Replace('-', '') }
    } finally {
        $inputStream.Dispose()
        if ($null -ne $hash) { $hash.Dispose() }
    }
}

# The archive must already pass Assert-PreviewArchive against trusted metadata.
function Expand-PreviewArchive {
    param(
        [Parameter(Mandatory)] [string] $ArchivePath,
        [Parameter(Mandatory)] [string] $Directory
    )

    $archive = [IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        $inventory = Get-PreviewArchiveInventory -Archive $archive
        # The caller supplies its own freshly created staging directory.
        $root = [IO.Path]::GetFullPath($Directory)
        foreach ($relative in $inventory.Directories) {
            $null = [IO.Directory]::CreateDirectory([IO.Path]::Combine($root, $relative))
        }
        $buffer = [byte[]]::new(65536)
        foreach ($relative in $inventory.Files.Keys) {
            $path = [IO.Path]::Combine($root, $relative)
            $out = [IO.File]::Open($path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
            try { Read-PreviewArchiveEntry -Entry $inventory.Files[$relative] -Buffer $buffer -OutputStream $out }
            finally { $out.Dispose() }
        }
    } finally { $archive.Dispose() }
}

# The archive must already pass Assert-PreviewArchive against trusted metadata.
function Confirm-PreviewDirectory {
    param(
        [Parameter(Mandatory)] [string] $ArchivePath,
        [Parameter(Mandatory)] [string] $Directory
    )

    $root = Get-Item -LiteralPath $Directory -Force -ErrorAction Stop
    if (-not $root.PSIsContainer -or ($root.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Preview destination is not a regular directory: $Directory"
    }
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ArchivePath)
    try {
        $inventory = Get-PreviewArchiveInventory -Archive $archive
        $buffer = [byte[]]::new(65536)
        $pending = [System.Collections.Generic.Stack[System.IO.DirectoryInfo]]::new()
        $pending.Push($root)
        while ($pending.Count -gt 0) {
            foreach ($item in $pending.Pop().EnumerateFileSystemInfos()) {
                $relative = [IO.Path]::GetRelativePath($root.FullName, $item.FullName).Replace('\', '/')
                if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                    throw "Linked preview path is not allowed: $relative"
                }
                if ($item -is [IO.DirectoryInfo]) {
                    if (-not $inventory.Directories.Remove($relative)) {
                        throw "Unexpected directory in extracted preview: $relative"
                    }
                    $pending.Push($item)
                    continue
                }
                if (-not $inventory.Files.ContainsKey($relative)) {
                    throw "Unexpected file in extracted preview: $relative"
                }
                $entry = $inventory.Files[$relative]
                if ($item.Length -ne $entry.Length) {
                    throw "Extracted preview file differs from GitHub ZIP: $relative"
                }
                $expectedHash = Read-PreviewArchiveEntry -Entry $entry -Buffer $buffer
                $actualHash = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256 -ErrorAction Stop).Hash
                if ($actualHash -ne $expectedHash) {
                    throw "Extracted preview file differs from GitHub ZIP: $relative"
                }
                $null = $inventory.Files.Remove($relative)
            }
        }
        if ($inventory.Files.Count -gt 0 -or $inventory.Directories.Count -gt 0) {
            throw 'Extracted preview is missing expected files or directories from the GitHub ZIP.'
        }
    } finally { $archive.Dispose() }
}
