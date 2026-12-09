# HeavenzFire Notory tracker

A PowerShell 5.1+ command-line tracker for the six study arts described in the project brief.

## Run

```powershell
.\HeavenzFire-Notory.ps1 -Art Grammar -Mode Status
.\HeavenzFire-Notory.ps1 -Art Memory -Mode Session
```

The default append-only session log is `notory-data/notory-log.jsonl` beside the script. Override it with `-DataPath`.

## What is measured

- `Status` reports the selected art, approximate lunar day, operative-day flag, four named time markers, and the supplied oration excerpt.
- `Session` appends a timestamped JSON Lines record with the art, lunar calculation, operative flag, and oration excerpt.
- Each record explicitly distinguishes a session invocation from evidence of retention or learning gain. To measure retention, separately record a recall attempt before consulting the source and compare it against a verified transcription.

## Important accuracy boundaries

- Lunar day is an **approximation** based on a fixed synodic-month calculation from 2000-01-06 18:14 UTC. It is not an astronomical ephemeris and does not establish a historically authoritative lunar calendar.
- The four labels (Morning, 3rd Hour, 9th Hour, Evening) are labels only. The script does not calculate local sunrise, sunset, or canonical hours.
- Oration strings are only the excerpts supplied in the project brief. Ellipses mark incomplete source text; the script does not invent missing words or claim to reproduce a complete edition.
- The tracker records study activity. It makes no claim that ritual practice produces supernatural, medical, or cognitive effects.

## Validation

Windows PowerShell 7 CI installs Pester and checks syntax, append behavior, JSONL validity, and invalid-art rejection.

```powershell
Install-Module Pester -MinimumVersion 5.0 -Scope CurrentUser -Force
Invoke-Pester .\tests\HeavenzFire-Notory.Tests.ps1
```
