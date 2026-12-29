#requires -Version 7.0
<#
编译 InstantGS Vulkan compute 着色器并生成 C++ SPIR-V 头文件。
需要 Khronos glslang（glslangValidator 或 glslang 均可）。示例：
  pwsh instantgs/vk_igs/build_shaders.ps1 -Glslang "$env:TEMP\opencode\glslang\bin\glslang.exe"
#>
param(
    [string]$Glslang = "$env:TEMP\opencode\glslang\bin\glslang.exe",
    [string]$AppCppDir = "C:\code\LoopGS-BA-ondevice-harmonyos\entry\src\main\cpp\vk_igs",
    [string]$AppSrcDir = "C:\code\media_code\instantgs\app_src\vk_igs"
)
$ErrorActionPreference = "Stop"
if (!(Test-Path $Glslang)) { throw "找不到 glslang: $Glslang" }
$shaderDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$comp = Join-Path $shaderDir "igs_raster_forward.comp"
$spv = Join-Path $shaderDir "igs_raster_forward.spv"
& $Glslang -V --target-env vulkan1.1 -S comp $comp -o $spv
if ($LASTEXITCODE -ne 0) { throw "glslang 失败 rc=$LASTEXITCODE" }
$bytes = [IO.File]::ReadAllBytes($spv)
if ($bytes.Length % 4 -ne 0) { throw "SPIR-V 长度非 4 字节对齐" }
$words = for ($i = 0; $i -lt $bytes.Length; $i += 4) { '0x{0:x8}u' -f [BitConverter]::ToUInt32($bytes, $i) }
$lines = @(
    '#pragma once',
    '// Auto-generated from instantgs/vk_igs/igs_raster_forward.comp via glslangValidator.',
    '#include <cstddef>',
    '#include <cstdint>',
    '',
    'namespace loopgs::igs::vk {',
    'inline constexpr uint32_t kSpv_igs_raster_forward[] = {'
)
for ($i = 0; $i -lt $words.Count; $i += 8) {
    $end = [Math]::Min($i + 8, $words.Count)
    $lines += '    ' + (($words[$i..($end - 1)]) -join ', ') + ','
}
$lines += @(
    '};',
    'inline constexpr size_t kSpv_igs_raster_forward_Bytes = sizeof(kSpv_igs_raster_forward);',
    '}  // namespace loopgs::igs::vk',
    ''
)
$header = ($lines -join "`n")
foreach ($dir in @($AppCppDir, $AppSrcDir)) {
    if ($dir.Length -eq 0) { continue }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    [IO.File]::WriteAllText((Join-Path $dir "spirv_igs_forward.h"), $header, [Text.UTF8Encoding]::new($false))
    Write-Host "header -> $(Join-Path $dir 'spirv_igs_forward.h')"
}
Remove-Item -LiteralPath $spv -Force -ErrorAction SilentlyContinue
Write-Host "SPIR-V $(($bytes.Length / 4)) words"
