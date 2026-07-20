param(
    [ValidateSet('AUTO', 'CPU', 'OPENCL')]
    [string]$Backend = 'AUTO',

    [string]$JavaRoot = $env:JAVA_HOME,

    [switch]$SequentialSystems
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$java = if ($JavaRoot) { Join-Path $JavaRoot 'bin\java.exe' } else { $null }

if (-not $java -or -not (Test-Path -LiteralPath $java -PathType Leaf)) {
    throw 'Pass -JavaRoot or set JAVA_HOME to a full JDK 25 installation.'
}

$lib = Join-Path $repo 'app\build\install\app\lib'
if (-not (Test-Path -LiteralPath (Join-Path $lib 'audiveris.jar') -PathType Leaf)) {
    throw 'Build the runnable distribution first: .\gradlew.bat :app:installDist'
}

$input = Join-Path $repo 'data\examples\SchbAvMaSample.pdf'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$run = Join-Path $repo "build\gpu-benchmark\$stamp-$($Backend.ToLowerInvariant())"
$tmpDir = Join-Path $run 'tmp'
$outDir = Join-Path $run 'out'
$log = Join-Path $run 'audiveris-raw.log'
New-Item -ItemType Directory -Force -Path $tmpDir, $outDir | Out-Null

$parallel = if ($SequentialSystems) { 'false' } else { 'true' }
$javaArgs = @(
    '--add-exports=java.desktop/sun.awt.image=ALL-UNNAMED',
    '--enable-native-access=ALL-UNNAMED',
    '-Dsun.java2d.uiScale.enabled=true',
    '-Dfile.encoding=UTF-8',
    "-Djava.io.tmpdir=$tmpDir",
    '-Xms512m',
    '-Xmx8G',
    '-cp',
    (Join-Path $lib '*'),
    'Audiveris',
    '-batch',
    '-constant',
    'org.audiveris.omr.sheet.SheetStub.printWatch=true',
    '-constant',
    'org.audiveris.omr.sheet.beam.SpotsBuilder.printWatch=true',
    '-constant',
    "org.audiveris.omr.ui.action.AdvancedTopics.processSystemsInParallel=$parallel",
    '-constant',
    "org.audiveris.omr.image.MorphoProcessor.backend=$Backend",
    '-constant',
    'org.audiveris.omr.image.MorphoProcessor.minOpenClPixels=1000000',
    '-transcribe',
    '-export',
    '-save',
    '-sheets',
    '1',
    '-output',
    $outDir,
    '--',
    $input
)

$timer = [Diagnostics.Stopwatch]::StartNew()
try {
    # Windows PowerShell surfaces native stderr as ErrorRecord objects. Audiveris and PDFBox use
    # stderr for ordinary diagnostics, so capture it without promoting it to a terminating error.
    $ErrorActionPreference = 'Continue'
    & $java @javaArgs *> $log
    $exitCode = $LASTEXITCODE
} finally {
    $ErrorActionPreference = 'Stop'
}
$timer.Stop()

$backendLines = @(Select-String -LiteralPath $log -Pattern 'Morphology backend=' | ForEach-Object {
    $_.Line
})
$musicXmlSha256 = $null
$mxl = Get-ChildItem -LiteralPath $outDir -Filter '*.mxl' -File | Select-Object -First 1

if ($mxl) {
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [IO.Compression.ZipFile]::OpenRead($mxl.FullName)

    try {
        $entry = $archive.Entries | Where-Object {
            $_.FullName -like '*.xml' -and $_.FullName -notlike 'META-INF/*'
        } | Select-Object -First 1

        if ($entry) {
            $stream = $entry.Open()
            $sha256 = [Security.Cryptography.SHA256]::Create()

            try {
                $musicXmlSha256 = [BitConverter]::ToString(
                    $sha256.ComputeHash($stream)
                ).Replace('-', '')
            } finally {
                $sha256.Dispose()
                $stream.Dispose()
            }
        }
    } finally {
        $archive.Dispose()
    }
}

[pscustomobject]@{
    Backend = $Backend
    ParallelSystems = -not $SequentialSystems
    ExitCode = $exitCode
    WallMs = $timer.ElapsedMilliseconds
    OutputDirectory = $outDir
    Log = $log
    Morphology = $backendLines -join [Environment]::NewLine
    MusicXmlPayloadSha256 = $musicXmlSha256
} | Format-List

if ($exitCode -ne 0) {
    throw "Audiveris benchmark failed with exit code $exitCode. See $log"
}
