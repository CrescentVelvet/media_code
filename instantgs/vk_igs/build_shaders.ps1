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

function Convert-SpvToWords([string]$spvPath) {
    $bytes = [IO.File]::ReadAllBytes($spvPath)
    if ($bytes.Length % 4 -ne 0) { throw "SPIR-V 长度非 4 字节对齐: $spvPath" }
    return ,@(for ($i = 0; $i -lt $bytes.Length; $i += 4) { '0x{0:x8}u' -f [BitConverter]::ToUInt32($bytes, $i) })
}

function Format-Words($words) {
    $out = @()
    for ($i = 0; $i -lt $words.Count; $i += 8) {
        $end = [Math]::Min($i + 8, $words.Count)
        $out += '    ' + (($words[$i..($end - 1)]) -join ', ') + ','
    }
    return $out
}

# 1) 独立前向探针（保留已有探针与校验路径）
$forwardComp = Join-Path $shaderDir "igs_raster_forward.comp"
$forwardSpv = Join-Path $shaderDir "igs_raster_forward.spv"
& $Glslang -V --target-env vulkan1.1 -S comp $forwardComp -o $forwardSpv
if ($LASTEXITCODE -ne 0) { throw "glslang 前向探针失败 rc=$LASTEXITCODE" }
$fwords = Convert-SpvToWords $forwardSpv
$flines = @(
    '#pragma once',
    '// Auto-generated from instantgs/vk_igs/igs_raster_forward.comp via glslang.',
    '#include <cstddef>',
    '#include <cstdint>',
    '',
    'namespace loopgs::igs::vk {',
    'inline constexpr uint32_t kSpv_igs_raster_forward[] = {'
) + (Format-Words $fwords) + @(
    '};',
    'inline constexpr size_t kSpv_igs_raster_forward_Bytes = sizeof(kSpv_igs_raster_forward);',
    '}  // namespace loopgs::igs::vk',
    ''
)
$fheader = ($flines -join "`n")
foreach ($dir in @($AppCppDir, $AppSrcDir)) {
    if ($dir.Length -eq 0) { continue }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    [IO.File]::WriteAllText((Join-Path $dir "spirv_igs_forward.h"), $fheader, [Text.UTF8Encoding]::new($false))
}
Remove-Item -LiteralPath $forwardSpv -Force -ErrorAction SilentlyContinue

# 2) 完整训练后端：同一 GLSL 源按入口宏编译为独立 compute 模块
$trainComp = Join-Path $shaderDir "igs_train.comp"
$entries = @(
    @('clear_counts', 'CLEAR_COUNTS'),
    @('project', 'PROJECT'),
    @('bin_count', 'BIN_COUNT'),
    @('prefix', 'PREFIX'),
    @('bin_fill', 'BIN_FILL'),
    @('sort', 'SORT'),
    @('forward', 'FORWARD'),
    @('loss_base', 'LOSS_BASE'),
    @('loss_ssim1', 'LOSS_SSIM1'),
    @('loss_ssim2', 'LOSS_SSIM2'),
    @('reduce_mse', 'REDUCE_MSE'),
    @('backward', 'BACKWARD'),
    @('reduce_params', 'REDUCE_PARAMS'),
    @('adam', 'ADAM')
)
$tlines = @(
    '#pragma once',
    '// Auto-generated from instantgs/vk_igs/igs_train.comp via glslang.',
    '#include <cstddef>',
    '#include <cstdint>',
    '',
    'namespace loopgs::igs::vk {'
)
$totalWords = 0
foreach ($entry in $entries) {
    $name = $entry[0]
    $macro = $entry[1]
    $spv = Join-Path $shaderDir ("igs_train_{0}.spv" -f $name)
    & $Glslang -V --target-env vulkan1.1 -S comp "-DK_$macro" $trainComp -o $spv
    if ($LASTEXITCODE -ne 0) { throw "glslang 训练内核 $name 失败 rc=$LASTEXITCODE" }
    $words = Convert-SpvToWords $spv
    $totalWords += $words.Count
    $tlines += "inline constexpr uint32_t kSpv_igs_train_${name}[] = {"
    $tlines += Format-Words $words
    $tlines += '};'
    $tlines += "inline constexpr size_t kSpv_igs_train_${name}_Bytes = sizeof(kSpv_igs_train_${name});"
    $tlines += ''
    Remove-Item -LiteralPath $spv -Force -ErrorAction SilentlyContinue
}
$tlines += '}  // namespace loopgs::igs::vk'
$tlines += ''
$theader = ($tlines -join "`n")
foreach ($dir in @($AppCppDir, $AppSrcDir)) {
    if ($dir.Length -eq 0) { continue }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    [IO.File]::WriteAllText((Join-Path $dir "spirv_igs_train.h"), $theader, [Text.UTF8Encoding]::new($false))
    Write-Host "header -> $(Join-Path $dir 'spirv_igs_train.h')"
}
Write-Host "SPIR-V forward=$($fwords.Count) words, trainer=$totalWords words"