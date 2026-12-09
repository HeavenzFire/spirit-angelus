#requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Grammar','Dialect','Rhetoric','Memory','Theology','Physic')]
    [string]$Art,

    [Parameter(Mandatory = $true)]
    [ValidateSet('Status','Session')]
    [string]$Mode,

    [string]$DataPath = (Join-Path $PSScriptRoot 'notory-data')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# These are excerpts exactly as supplied in the project brief. Ellipses indicate
# that the complete source wording was not provided; this script does not invent it.
$ArtCatalog = @{
    Grammar  = @{ Notes = 3; Oration = 'Hely. Scemath Amazaz...' }
    Dialect  = @{ Notes = 2; Oration = 'Lameth. Leynach. Semach. Belmay.' }
    Rhetoric = @{ Notes = 4; Oration = 'Elmot. Sehel. Hemech. Zaba.' }
    Memory   = @{ Notes = $null; Oration = 'Theos Megale' }
    Theology = @{ Notes = 7; Oration = 'Assaylemath. Assay. Lemath. Azzabue.' }
    Physic   = @{ Notes = $null; Oration = 'Ihesus fili Dominus Incomprehensibilis...' }
}

$OperativeDays = @(4, 8, 12, 16, 24, 28, 13)
$TimeMarkers = @('Morning', '3rd Hour', '9th Hour', 'Evening')

function Get-LunarDay {
    # Approximate synodic age using the known 2000-01-06 18:14 UTC new moon.
    # This is a reproducible calendar estimate, not an astronomical ephemeris.
    $epoch = [DateTimeOffset]::Parse('2000-01-06T18:14:00Z')
    $synodicMonth = 29.530588853
    $elapsed = ([DateTimeOffset]::UtcNow - $epoch).TotalDays
    $age = (($elapsed % $synodicMonth) + $synodicMonth) % $synodicMonth
    return [pscustomobject]@{
        AgeDays = [math]::Round($age, 3)
        LunarDay = ([int][math]::Floor($age)) + 1
    }
}

function Get-SessionLogPath {
    param([string]$Root)
    if ([IO.Path]::GetExtension($Root) -eq '.jsonl') {
        $parent = Split-Path -Parent $Root
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Path $parent -Force | Out-Null
        }
        return $Root
    }
    if (-not (Test-Path -LiteralPath $Root)) {
        New-Item -ItemType Directory -Path $Root -Force | Out-Null
    }
    return (Join-Path $Root 'notory-log.jsonl')
}

$lunar = Get-LunarDay
$operative = $OperativeDays -contains $lunar.LunarDay
$entry = $ArtCatalog[$Art]

if ($Mode -eq 'Status') {
    [pscustomobject]@{
        Art = $Art
        Notes = $entry.Notes
        TimestampLocal = [DateTimeOffset]::Now.ToString('o')
        LunarDay = $lunar.LunarDay
        LunarAgeDays = $lunar.AgeDays
        IsOperative = $operative
        OperativeDays = $OperativeDays
        TimeMarkers = $TimeMarkers
        OrationExcerpt = $entry.Oration
        OrationIsComplete = ($entry.Oration -notmatch '\.\.\.$')
        CalendarMethod = 'Approximate synodic-month calculation from 2000-01-06T18:14:00Z'
    } | Format-List
    return
}

$logPath = Get-SessionLogPath -Root $DataPath
$record = [ordered]@{
    SchemaVersion = 1
    TimestampUtc = [DateTimeOffset]::UtcNow.ToString('o')
    TimestampLocal = [DateTimeOffset]::Now.ToString('o')
    Art = $Art
    Notes = $entry.Notes
    LunarDay = $lunar.LunarDay
    LunarAgeDays = $lunar.AgeDays
    IsOperative = $operative
    TimeMarkers = $TimeMarkers
    OrationExcerpt = $entry.Oration
    EvidenceType = 'Session invocation; not evidence of retention or learning gain'
}
$jsonLine = ($record | ConvertTo-Json -Depth 5 -Compress) + [Environment]::NewLine
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
[IO.File]::AppendAllText($logPath, $jsonLine, $utf8NoBom)

[pscustomobject]@{
    Recorded = $true
    LogPath = $logPath
    TimestampUtc = $record.TimestampUtc
    Art = $Art
    LunarDay = $lunar.LunarDay
    IsOperative = $operative
    EvidenceType = $record.EvidenceType
} | Format-List
