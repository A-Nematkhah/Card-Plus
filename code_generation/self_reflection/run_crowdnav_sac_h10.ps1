[CmdletBinding()]
param(
    [string]$Out = "logs/crowdnav_sac/h10_sim_reward_1m",
    [ValidateRange(1, 2147483647)][int]$Steps = 1000000,
    [ValidateRange(1, 2147483647)][int]$EvalEvery = 50000,
    [ValidateRange(1, 2147483647)][int]$EvalEpisodes = 100,
    [int]$EvalSeed = 20001,
    [switch]$Resume,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..")).Path
$root = if ([IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $repo $Out }
$python = (Get-Command python -CommandType Application | Select-Object -First 1).Source

$plans = foreach ($seed in 1, 2) {
    $directory = Join-Path $root "seed_$seed"
    if (Test-Path -LiteralPath $directory -PathType Leaf) {
        throw "Expected an output directory, found a file: $directory"
    }
    $checkpoint = Get-ChildItem -LiteralPath (Join-Path $directory "checkpoints") -Directory -ErrorAction SilentlyContinue |
        Where-Object {
            $_.Name -match '^step_\d+$' -and
            (Test-Path -LiteralPath (Join-Path $_.FullName "model.zip") -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $_.FullName "report.json") -PathType Leaf) -and
            (Test-Path -LiteralPath (Join-Path $_.FullName "replay.pkl.gz") -PathType Leaf)
        } | Sort-Object Name -Descending | Select-Object -First 1
    $action = if ($checkpoint) { "resume" } elseif (Test-Path -LiteralPath $directory) { "restart" } else { "start" }
    Write-Host "Seed ${seed}: $action ($directory)"
    [pscustomobject]@{ Seed = $seed; Directory = $directory; Action = $action }
}
if ($DryRun) { return }

$jobs = @()
try {
    foreach ($plan in $plans) {
        $jobs += Start-Job -Name "SAC-H10-seed-$($plan.Seed)" -ArgumentList @(
            $repo, $python, $plan.Directory, $plan.Seed, $Steps, $EvalEvery, $EvalEpisodes, $EvalSeed, $plan.Action
        ) -ScriptBlock {
            param($repo, $python, $directory, $seed, $steps, $evalEvery, $evalEpisodes, $evalSeed, $action)
            $ErrorActionPreference = "Stop"
            Set-Location -LiteralPath $repo
            $arguments = @(
                "-u", "-m", "code_generation.self_reflection.crowdnav_sac_h10",
                "--out", $directory, "--steps", $steps, "--eval-every", $evalEvery,
                "--eval-episodes", $evalEpisodes, "--seed", $seed,
                "--eval-phase", "val", "--eval-seed", $evalSeed,
                "--device", "cpu", "--torch-threads", "2"
            )
            if ($action -eq "resume") {
                $arguments += "--resume"
            } elseif ($action -eq "restart") {
                $archiveName = "seed_${seed}_interrupted_$([guid]::NewGuid().ToString('N'))"
                Rename-Item -LiteralPath $directory -NewName $archiveName
                Write-Output "Seed $seed previous output preserved in $archiveName."
            }
            & $python @arguments
            if ($LASTEXITCODE -ne 0) {
                throw "Seed $seed failed with exit code $LASTEXITCODE. Output: $directory"
            }
            Write-Output "Seed $seed report: $(Join-Path $directory 'report.json')"
        }
    }
    while (@($jobs | Where-Object State -in @("Running", "NotStarted")).Count -gt 0) {
        Receive-Job -Job $jobs -ErrorAction Continue
        Start-Sleep -Seconds 2
    }
    foreach ($job in $jobs) {
        Write-Host "[$($job.Name)] $($job.State)"
        Receive-Job -Job $job -ErrorAction Continue
    }
    if (@($jobs | Where-Object State -ne "Completed").Count -gt 0) {
        throw "One or more SAC runs failed."
    }
} finally {
    foreach ($job in $jobs) {
        if ($job.State -in @("Running", "NotStarted")) { Stop-Job -Job $job }
        Remove-Job -Job $job
    }
}
