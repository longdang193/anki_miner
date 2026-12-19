# Helpers for authenticating a portable preview before any of its code is run.
function Get-PreviewArchiveInventory {
    param([Parameter(Mandatory)] [System.IO.Compression.ZipArchive] $Archive)

    $files = [System.Collections.Generic.Dictionary[string, System.IO.Compression.ZipArchiveEntry]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    $directories = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $explicitEntries = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    $hasRuntimeFile = $false
    foreach ($entry in $Archive.Entries) {
        $name = $entry.FullName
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
        $actualHash = (Get-FileHash -InputStream $stream -Algorithm SHA256 -ErrorAction Stop).Hash
        if ($actualHash -ne $expectedHash) { throw 'Preview ZIP does not match the SHA-256 digest from GitHub.' }
        $stream.Position = 0
        $archive = [System.IO.Compression.ZipArchive]::new(
            $stream, [System.IO.Compression.ZipArchiveMode]::Read, $true)
        try { $null = Get-PreviewArchiveInventory -Archive $archive }
        finally { $archive.Dispose() }
    } finally { $stream.Dispose() }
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
                $stream = $entry.Open()
                try { $expectedHash = (Get-FileHash -InputStream $stream -Algorithm SHA256 -ErrorAction Stop).Hash }
                finally { $stream.Dispose() }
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
