param(
    [Parameter(Mandatory=$true, Position=0)]
    [string]$Path,

    [string]$ReportPath  # optional override for report
)

if (-not (Test-Path $Path)) {
    throw "File not found: $Path"
}

$dumpbin = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\14.42.34433\bin\Hostx64\x64\dumpbin.exe"
if (-not (Test-Path $dumpbin)) {
    throw "dumpbin.exe not found at $dumpbin"
}

Write-Host "=== Headers ==="
& $dumpbin /headers $Path

Write-Host "`n=== Exports ==="
& $dumpbin /exports $Path

# Write full report
if (-not $ReportPath) {
    $dir  = Split-Path -Parent $Path
    $base = Split-Path -LeafBase $Path
    $ReportPath = Join-Path $dir "$base.dumpbin.txt"
}
Write-Host "`nSaving full dump to $ReportPath"
& $dumpbin /all $Path | Out-File -FilePath $ReportPath -Encoding utf8

# --- Check for debug info (PDB) ---
Write-Host "`n=== Debug Directory Check ==="
$pdbInfo = & $dumpbin /headers $Path | Select-String -Pattern "Debug Directory"
if ($pdbInfo) {
    Write-Host "Debug directory entry found."
    # Try to dump PDB path
    $pdbPath = & $dumpbin /headers $Path | Select-String -Pattern "\.pdb"
    if ($pdbPath) {
        Write-Host "PDB path(s) referenced in binary:"
        $pdbPath | ForEach-Object { Write-Host "  $_" }
    }
    else {
        Write-Host "Debug info present, but no explicit PDB path string found."
    }
} else {
    Write-Host "No debug directory found in PE headers (likely built without /Zi or /DEBUG)."
}
