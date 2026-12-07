BeforeAll {
    $script:entry = Join-Path $PSScriptRoot '..\HeavenzFire-Notory.ps1'
}

Describe 'HeavenzFire-Notory' {
    It 'parses without PowerShell syntax errors' {
        $tokens = $null
        $errors = $null
        [System.Management.Automation.Language.Parser]::ParseFile(
            $script:entry, [ref]$tokens, [ref]$errors
        ) | Out-Null
        $errors | Should -BeNullOrEmpty
    }

    It 'appends a valid session record without overwriting earlier records' {
        $temp = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString('N'))
        try {
            & $script:entry -Art Memory -Mode Session -DataPath $temp | Out-Null
            & $script:entry -Art Grammar -Mode Session -DataPath $temp | Out-Null
            $log = Join-Path $temp 'notory-log.jsonl'
            $lines = @(Get-Content -LiteralPath $log)
            $lines.Count | Should -Be 2
            $first = $lines[0] | ConvertFrom-Json
            $second = $lines[1] | ConvertFrom-Json
            $first.Art | Should -Be 'Memory'
            $second.Art | Should -Be 'Grammar'
            $first.SchemaVersion | Should -Be 1
            $first.TimestampUtc | Should -Not -BeNullOrEmpty
            $first.EvidenceType | Should -Match 'not evidence of retention'
        }
        finally {
            if (Test-Path -LiteralPath $temp) {
                Remove-Item -LiteralPath $temp -Recurse -Force
            }
        }
    }

    It 'rejects an unknown art' {
        { & $script:entry -Art Unknown -Mode Status } | Should -Throw
    }
}
