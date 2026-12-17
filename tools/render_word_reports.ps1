param(
    [Parameter(Mandatory = $true)][string]$DocumentRoot,
    [Parameter(Mandatory = $true)][string]$RenderRoot
)
$ErrorActionPreference = 'Stop'
$documentDirectory = (Resolve-Path -LiteralPath $DocumentRoot).Path
$renderDirectory = [System.IO.Path]::GetFullPath($RenderRoot)
[void][System.IO.Directory]::CreateDirectory($renderDirectory)
$wordRenderer = $null
$activeDocument = $null
$results = @()
try {
    $wordRenderer = New-Object -ComObject Word.Application
    $wordRenderer.Visible = $false
    $wordRenderer.DisplayAlerts = 0
    foreach ($file in Get-ChildItem -LiteralPath $documentDirectory -Filter '*.docx' -File) {
        $targetDirectory = Join-Path $renderDirectory $file.BaseName
        [void][System.IO.Directory]::CreateDirectory($targetDirectory)
        $pdf = Join-Path $targetDirectory 'document.pdf'
        $activeDocument = $wordRenderer.Documents.Open($file.FullName, $false, $true, $false)
        $activeDocument.ExportAsFixedFormat($pdf, 17)
        $pages = $activeDocument.ComputeStatistics(2)
        $activeDocument.Close($false)
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($activeDocument)
        $activeDocument = $null
        $results += [PSCustomObject]@{ document = $file.Name; pdf = $pdf; pages = $pages; renderer = 'Microsoft Word PDF export' }
        Write-Output ($file.Name + ': ' + $pages + ' pages')
    }
    $results | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $renderDirectory 'render_manifest.json') -Encoding utf8
}
finally {
    if ($activeDocument) { $activeDocument.Close($false) }
    if ($wordRenderer) {
        $wordRenderer.Quit($false)
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($wordRenderer)
    }
}
