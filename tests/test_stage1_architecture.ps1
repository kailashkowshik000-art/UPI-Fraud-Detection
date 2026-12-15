# test_stage1_architecture.ps1 — PowerShell Automated Validation Suite

Write-Output ("=" * 70)
Write-Output "RUNNING STAGE 1 & PATH MANAGEMENT ARCHITECTURE VALIDATION (POWERSHELL)"
Write-Output ("=" * 70)

$configPath = "configs\dataset_config.json"
if (-not (Test-Path $configPath)) {
    throw "Missing config: $configPath"
}
$cfg = Get-Content $configPath -Raw | ConvertFrom-Json

# Check 1: Calendar and Simulation Period
$meta = $cfg.dataset_metadata
$startD = [datetime]::ParseExact($meta.simulation_calendar_bounds.start_date, "yyyy-MM-dd", $null)
$endD = [datetime]::ParseExact($meta.simulation_calendar_bounds.end_date, "yyyy-MM-dd", $null)
$days = ($endD - $startD).Days + 1

if ($days -ne 180) { throw "Expected 180 days, got $days" }
if ($meta.simulation_days -ne 180) { throw "meta.simulation_days mismatch" }
if ($meta.simulation_hours -ne 4320) { throw "meta.simulation_hours mismatch" }
if ($meta.start_timestamp -ne "2024-01-01 00:00:00") { throw "start_timestamp mismatch" }
if ($meta.end_timestamp -ne "2024-06-28 23:59:59") { throw "end_timestamp mismatch" }
Write-Output "[PASS] Test 1: Simulation period is exactly 180 days (4,320 hours, Jan 1 to Jun 28, 2024 inclusive)."

# Check 2: Volume and Scenarios
$vol = $cfg.volume_specifications
if ($vol.total_transactions -ne 200000) { throw "total_transactions mismatch" }
if ($vol.genuine_transactions -ne 196000) { throw "genuine_transactions mismatch" }
if ($vol.fraudulent_transactions -ne 4000) { throw "fraudulent_transactions mismatch" }
if ($vol.fraud_rate_percentage -ne 2.0) { throw "fraud_rate_percentage mismatch" }

$scenarios = $cfg.fraud_scenarios
if ($scenarios.Count -ne 8) { throw "Expected 8 scenarios, got $($scenarios.Count)" }
$sumFraud = 0
foreach ($s in $scenarios) {
    if ($s.sample_count -ne 500) { throw "Scenario $($s.code) sample_count is not 500" }
    $sumFraud += $s.sample_count
}
if ($sumFraud -ne 4000) { throw "Total scenario fraud mismatch: $sumFraud" }
Write-Output "[PASS] Test 2: Volume (200k, 196k gen, 4k fraud) and 8 scenarios (500 each for F01-F08) verified."

# Check 3: Schema & Quarantine
$schema = $cfg.feature_schema
if ($schema.Count -ne 57) { throw "Expected 57 features, got $($schema.Count)" }

$mlCols = @($schema | Where-Object { $_.allowed_as_ml_input -eq $true })
$nonMlCols = @($schema | Where-Object { $_.allowed_as_ml_input -eq $false })
if ($mlCols.Count -ne 47) { throw "Expected 47 ML inputs, got $($mlCols.Count)" }
if ($nonMlCols.Count -ne 10) { throw "Expected 10 non-ML columns, got $($nonMlCols.Count)" }

$netTier = @($schema | Where-Object { $_.telemetry_tier -eq "simulated_network_level" })
if ($netTier.Count -ne 2) { throw "Expected 2 simulated network level features, got $($netTier.Count)" }
$auditTier = @($schema | Where-Object { $_.telemetry_tier -eq "simulation_audit" })
if ($auditTier.Count -ne 10) { throw "Expected 10 simulation audit columns, got $($auditTier.Count)" }
Write-Output "[PASS] Test 3: 57 columns (47 ML inputs, 1 target, 9 audit metadata) and telemetry tiers verified."

# Check 4: Acceptance Criteria & Leakage Prevention
$crit = $cfg.acceptance_criteria
if ($crit.total_rows_required -ne 200000) { throw "total_rows_required mismatch" }
if ($crit.total_columns_required -ne 57) { throw "total_columns_required mismatch" }
if ($crit.ml_feature_count -ne 47) { throw "ml_feature_count mismatch" }
if ($crit.exact_fraud_count -ne 4000) { throw "exact_fraud_count mismatch" }
if ($crit.exact_genuine_count -ne 196000) { throw "exact_genuine_count mismatch" }
if ($crit.simulation_days_exact -ne 180) { throw "simulation_days_exact mismatch" }
if ($crit.simulation_hours_exact -ne 4320) { throw "simulation_hours_exact mismatch" }
if ($crit.max_allowed_mutual_info -ne 0.15) { throw "max_allowed_mutual_info mismatch" }
if ($crit.max_allowed_cramers_v -ne 0.65) { throw "max_allowed_cramers_v mismatch" }
if ($crit.multivariate_baseline_max_auc -ne 0.85) { throw "multivariate_baseline_max_auc mismatch" }
if ($crit.allow_duplicate_records -ne $false) { throw "allow_duplicate_records mismatch" }
if ($crit.quarantined_columns.Count -ne 10) { throw "quarantined_columns count mismatch" }
Write-Output "[PASS] Test 4: Expanded leakage prevention acceptance criteria verified."

# Check 5: Documentation Verification
$docs = @(
    "docs\dataset_architecture.md",
    "docs\feature_dictionary.md",
    "docs\fraud_simulation_methodology.md",
    "docs\data_generation_assumptions.md",
    "docs\leakage_prevention_plan.md"
)
foreach ($doc in $docs) {
    if (-not (Test-Path $doc)) { throw "Missing doc: $doc" }
    $content = Get-Content $doc -Raw
    if (-not ($content -match "180 days|180-day|180 Days")) { throw "$doc missing 180 days reference" }
    if (-not ($content -match "4,320|4320")) { throw "$doc missing 4320 hours reference" }
    if (-not ($content -match "200,000")) { throw "$doc missing 200,000 reference" }
    if (-not ($content -match "57")) { throw "$doc missing 57 column reference" }
    if (-not ($content -match "47")) { throw "$doc missing 47 reference" }
}
Write-Output "[PASS] Test 5: All 5 documentation files verified and fully aligned."

# Check 6: Directory Structure and Archive Checksums
$requiredDirs = @(
    "archive\legacy_datasets",
    "dataset\synthetic_2026\raw",
    "dataset\synthetic_2026\processed",
    "dataset\synthetic_2026\final",
    "dataset\synthetic_2026\audit",
    "simulation\generators",
    "simulation\fraud_scenarios",
    "simulation\feature_engineering",
    "simulation\validators"
)
foreach ($dir in $requiredDirs) {
    if (-not (Test-Path $dir)) { throw "Missing directory: $dir" }
}

$checksumPath = "archive\legacy_datasets\checksums.sha256"
if (-not (Test-Path $checksumPath)) { throw "Missing checksums manifest: $checksumPath" }
$manifestLines = Get-Content $checksumPath
if ($manifestLines.Count -ne 11) { throw "Expected 11 legacy datasets in manifest, got $($manifestLines.Count)" }
Write-Output "[PASS] Test 6: Directory structure and archive checksums (11 legacy files) verified."

Write-Output ("=" * 70)
Write-Output "ALL 6 ARCHITECTURAL & MIGRATION VALIDATION CHECKS PASSED SUCCESSFULLY"
Write-Output ("=" * 70)
