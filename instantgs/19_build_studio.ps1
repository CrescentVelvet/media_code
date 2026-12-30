#requires -Version 7.0
# Build the unsigned Studio package. No phone access or installation.
[CmdletBinding()]
param(
    [string]$Reference = $env:IGS_LOOPGS_DIR,
    [string]$DevEco = $env:DEVECO_HOME,
    [string]$Python = 'python',
    [string]$Glslang = ''
)
$ErrorActionPreference = 'Stop'
if (!$DevEco) { throw 'Set -DevEco or DEVECO_HOME to the DevEco Studio directory.' }
if (!$Reference) { $Reference = Join-Path $PSScriptRoot 'LoopGS-BA-ondevice' }
$Reference = (Resolve-Path -LiteralPath $Reference).ProviderPath
$DevEco = (Resolve-Path -LiteralPath $DevEco).ProviderPath
$root = Join-Path $PSScriptRoot 'InstantGS-Studio'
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
        throw 'This entry builds an unsigned HAP. Use DevEco for locally signed profiles.'
    }
    & $pythonExe 'prepare.py' --reference $Reference
    if ($LASTEXITCODE) { throw "Runtime preparation failed ($LASTEXITCODE)" }
    & "$DevEco\tools\ohpm\bin\ohpm.bat" install
    if ($LASTEXITCODE) { throw "ohpm install failed ($LASTEXITCODE)" }
    & "$DevEco\tools\node\node.exe" "$DevEco\tools\hvigor\bin\hvigorw.js" assembleHap --mode module -p product=default --no-daemon
    if ($LASTEXITCODE) { throw "assembleHap failed ($LASTEXITCODE)" }
    $hap = Get-Item -LiteralPath 'entry/build/default/outputs/default/entry-default-unsigned.hap'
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
    Write-Output "Studio $bundle ($($hap.Length) bytes)"
    Get-FileHash -LiteralPath $hap.FullName -Algorithm SHA256 | Format-List Hash,Path
} finally {
    Pop-Location
    $env:PATH = $oldPath
    $env:DEVECO_SDK_HOME = $oldSdk
    $env:JAVA_HOME = $oldJava
}
