# Solve experiment on the Bernasconi instances, Windows version (same as solve_bernasconi_all.sh).
# Resumable: rerun after an interruption.
#   variants: st2 / st3 / st4 = spanning tree |F| <= 2 / 3 / 4 (staged), flower, ri;
#             the first variant also computes the baseline, the others reuse it.
#   usage:  powershell -ExecutionPolicy Bypass -File solve_bernasconi_all.ps1 [-Threads 6] [-Variants st2,flower]
param([int]$Threads = 6, [string[]]$Variants = @("st2", "st3", "st4", "flower", "ri"),
      [string]$Python = "C:/Users/detto/miniconda3/envs/bpo/python.exe")
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
$first = $null
foreach ($v in $Variants) {
    switch -regex ($v) {
        '^st[234]$'      { $fam = @("--family", "st", "--max-F", $v.Substring(2)) }
        '^(flower|ri)$'  { $fam = @("--family", $v) }
        default          { throw "unknown variant $v" }
    }
    $out = "bern_results/solve_$v"
    $a = @("-u", "solve_bernasconi.py", "--instances", "upto15k") + $fam + @("--threads", $Threads, "--out", $out)
    if ($first) { $a += @("--reuse-base", $first) } else { $first = $out }
    & $Python @a
}
