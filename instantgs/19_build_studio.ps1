#requires -Version 7.0
# Optional local signing takes place in an isolated copy. Never installs the HAP.
[CmdletBinding()]
param(
    [string]$Reference = $env:IGS_LOOPGS_DIR,
    [string]$DevEco = $env:DEVECO_HOME,
    [string]$Python = 'python',
    [string]$Glslang = '',
    [string]$SigningProject = ''
)
$ErrorActionPreference = 'Stop'
if (!$DevEco) { throw 'Set -DevEco or DEVECO_HOME to the DevEco Studio directory.' }
if (!$Reference) { $Reference = Join-Path $PSScriptRoot 'LoopGS-BA-ondevice' }
$Reference = (Resolve-Path -LiteralPath $Reference).ProviderPath
$DevEco = (Resolve-Path -LiteralPath $DevEco).ProviderPath
$root = Join-Path $PSScriptRoot 'InstantGS-Studio'
$scratch = $null
if ($SigningProject) {
    $SigningProject = (Resolve-Path -LiteralPath $SigningProject).ProviderPath
}
$pythonExe = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$oldPath = $env:PATH
$oldSdk = $env:DEVECO_SDK_HOME
$oldJava = $env:JAVA_HOME
Push-Location -LiteralPath $root
try {
    $env:DEVECO_SDK_HOME = Join-Path $DevEco 'sdk'
    $env:JAVA_HOME = Join-Path $DevEco 'jbr'
    $env:PATH = "$DevEco\tools\ohpm\bin;$DevEco\tools\node;$DevEco\jbr\bin;$oldPath"
    if ($Glslang) {
        $command = Get-Item -LiteralPath $Glslang
        if ($command.Name -notin 'glslang.exe','glslangValidator.exe') {
            throw 'Expected glslang.exe or glslangValidator.exe'
        }
        $env:PATH = "$($command.DirectoryName);$env:PATH"
    }
    $profile = Get-Content -LiteralPath 'build-profile.json5' -Raw | ConvertFrom-Json
    if ($profile.app.signingConfigs -or $profile.app.products.signingConfig) {
        throw 'Keep the tracked Studio profile unsigned. Pass a separate -SigningProject.'
    }
    & $pythonExe 'prepare.py' --reference $Reference
    if ($LASTEXITCODE) { throw "Runtime preparation failed ($LASTEXITCODE)" }
    $variant = 'unsigned'
    if ($SigningProject) {
        $bundleName = (Get-Content 'AppScope/app.json5' -Raw | ConvertFrom-Json).app.bundleName
        $localApp = Get-Content -LiteralPath (Join-Path $SigningProject 'AppScope/app.json5') -Raw | ConvertFrom-Json
        if (!$bundleName -or $bundleName -ne $localApp.app.bundleName) { throw 'Signing project bundle mismatch' }
        $local = Get-Content -LiteralPath (Join-Path $SigningProject 'build-profile.json5') -Raw | ConvertFrom-Json
        $name = ($local.app.products | Where-Object name -eq 'default').signingConfig
        $cfg = @($local.app.signingConfigs | Where-Object name -eq $name)
        if (!$name -or $cfg.Count -ne 1) { throw 'Expected one local signing configuration for default' }
        foreach ($key in 'certpath','storeFile','profile') {
            $path = $cfg[0].material.$key
            if (![IO.Path]::IsPathFullyQualified($path) -or !(Test-Path -LiteralPath $path -PathType Leaf)) {
                throw "Missing absolute signing file for $key"
            }
        }
        $variant = 'signed'
        $scratch = Join-Path ([IO.Path]::GetTempPath()) ("igs-sign-" + [guid]::NewGuid().ToString('N'))
        $null = New-Item -ItemType Directory -Path "$scratch/entry"
        Copy-Item -LiteralPath 'AppScope','hvigor','hvigorfile.ts','oh-package.json5' -Destination $scratch -Recurse
        Copy-Item -LiteralPath 'entry/src','entry/build-profile.json5','entry/hvigorfile.ts','entry/oh-package.json5' -Destination "$scratch/entry" -Recurse
        $profile.app | Add-Member -NotePropertyName signingConfigs -NotePropertyValue $cfg -Force
        $profile.app.products[0] | Add-Member -NotePropertyName signingConfig -NotePropertyValue $name -Force
        [IO.File]::WriteAllText("$scratch/build-profile.json5", ($profile | ConvertTo-Json -Depth 32))
        Set-Location -LiteralPath $scratch
    }
    & "$DevEco\tools\ohpm\bin\ohpm.bat" install
    if ($LASTEXITCODE) { throw "ohpm install failed ($LASTEXITCODE)" }
    & "$DevEco\tools\node\node.exe" "$DevEco\tools\hvigor\bin\hvigorw.js" assembleHap --mode module -p product=default --no-daemon
    if ($LASTEXITCODE) { throw "assembleHap failed ($LASTEXITCODE)" }
    $relative = "entry/build/default/outputs/default/entry-default-$variant.hap"
    $hap = Get-Item -LiteralPath $relative
    $zip = [IO.Compression.ZipFile]::OpenRead($hap.FullName)
    try {
        foreach ($name in 'module.json','libs/arm64-v8a/libentry.so','ets/modules.abc') {
            if (!$zip.GetEntry($name).Length) { throw "Missing or empty HAP entry $name" }
        }
        $reader = [IO.StreamReader]::new($zip.GetEntry('module.json').Open())
        try { $bundle = ($reader.ReadToEnd() | ConvertFrom-Json).app.bundleName }
        finally { $reader.Dispose() }
        $expected = (Get-Content -LiteralPath 'AppScope/app.json5' -Raw | ConvertFrom-Json).app.bundleName
        if (!$expected -or $bundle -ne $expected) { throw "Unexpected HAP bundle $bundle" }
    } finally { $zip.Dispose() }
    if ($scratch) {
        $target = Join-Path $root $relative
        $null = New-Item -ItemType Directory -Force -Path (Split-Path -Parent $target)
        $hap = Copy-Item -LiteralPath $hap.FullName -Destination $target -PassThru -Force
    }
    Write-Output "Studio $variant $bundle ($($hap.Length) bytes)"
    Get-FileHash -LiteralPath $hap.FullName -Algorithm SHA256 | Format-List Hash,Path
} finally {
    Pop-Location
    $env:PATH = $oldPath
    $env:DEVECO_SDK_HOME = $oldSdk
    $env:JAVA_HOME = $oldJava
    if ($scratch -and (Test-Path -LiteralPath $scratch)) {
        $resolved = (Resolve-Path -LiteralPath $scratch).ProviderPath
        if ($resolved -eq $scratch -and (Split-Path -Leaf $resolved) -match '^igs-sign-[0-9a-f]{32}$') {
            Remove-Item -LiteralPath $resolved -Recurse -Force
        }
    }
}
