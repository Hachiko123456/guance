<#
.SYNOPSIS
    Guance Ops Console - Unified interactive TUI & CLI entry point for Guance operations.
.DESCRIPTION
    Single source-of-truth dispatcher for daily Guance model publishing, release packaging,
    peer sync, data transfer, match review, and verification workflows.
    Compatible with Windows PowerShell 5.1 and PowerShell 7+ (pwsh).
.EXAMPLE
    .\ops.ps1
    .\ops.ps1 list
    .\ops.ps1 publish --notes "p3-3 release"
    .\ops.ps1 pack-thin --dry-run
    .\ops.ps1 test
#>
param(
    [Parameter(Position = 0)]
    [string]$Command = '',
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$PassThruArgs = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$Script:RepoRoot = $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Script:RepoRoot)) {
    $Script:RepoRoot = (Get-Location).Path
}
$Script:ESC = [char]27

# Ensure UTF-8 I/O for PowerShell 5.1 / 7 and Python child processes
try {
    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [Console]::InputEncoding = $utf8NoBom
    [Console]::OutputEncoding = $utf8NoBom
    $OutputEncoding = $utf8NoBom
} catch {
}
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

# Enable ANSI Virtual Terminal processing on legacy Windows conhost when attached to a console
function Enable-VirtualTerminal {
    if ([Console]::IsOutputRedirected) { return }
    try {
        if (-not ('GuanceVT.NativeMethods' -as [type])) {
            Add-Type -Namespace 'GuanceVT' -Name 'NativeMethods' -MemberDefinition @'
[DllImport("kernel32.dll", SetLastError = true)]
public static extern IntPtr GetStdHandle(int nStdHandle);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool GetConsoleMode(IntPtr hConsoleHandle, out uint lpMode);
[DllImport("kernel32.dll", SetLastError = true)]
public static extern bool SetConsoleMode(IntPtr hConsoleHandle, uint dwMode);
'@ -ErrorAction Stop | Out-Null
        }
        $handle = [GuanceVT.NativeMethods]::GetStdHandle(-11)
        $mode = [uint32]0
        if ([GuanceVT.NativeMethods]::GetConsoleMode($handle, [ref]$mode)) {
            if (($mode -band 0x0004) -eq 0) {
                [void][GuanceVT.NativeMethods]::SetConsoleMode($handle, ($mode -bor 0x0004))
            }
        }
    } catch {
    }
}

# Guance Dark Tactical Palette (24-bit TrueColor ANSI; falls back gracefully when NO_COLOR=1)
$Script:UseColor = ($env:NO_COLOR -ne '1')

function Set-Fg([int]$r, [int]$g, [int]$b) {
    if (-not $Script:UseColor) { return '' }
    return "$($Script:ESC)[38;2;$r;$g;${b}m"
}

function Set-Bg([int]$r, [int]$g, [int]$b) {
    if (-not $Script:UseColor) { return '' }
    return "$($Script:ESC)[48;2;$r;$g;${b}m"
}

$Script:C = @{
    Reset      = if ($Script:UseColor) { "$($Script:ESC)[0m" } else { '' }
    Bold       = if ($Script:UseColor) { "$($Script:ESC)[1m" } else { '' }
    Dim        = if ($Script:UseColor) { "$($Script:ESC)[2m" } else { '' }
    Cyan       = Set-Fg 56 189 248     # #38BDF8 accent / header / active border
    Teal       = Set-Fg 45 212 191     # #2DD4BF group title
    Ice        = Set-Fg 241 245 249    # #F1F5F9 primary text
    Silver     = Set-Fg 203 213 225    # #CBD5E1 secondary text
    Muted      = Set-Fg 148 163 184    # #94A3B8 labels / subtle hints
    Slate      = Set-Fg 71 85 105      # #475569 borders / dividers
    Green      = Set-Fg 52 211 153     # #34D399 healthy / success
    Amber      = Set-Fg 251 191 36     # #FBBF24 active cursor / warning
    Coral      = Set-Fg 251 113 133    # #FB7185 error / destructive notice
    FocusBg    = Set-Bg 30 41 59       # #1E293B selected row fill
    HeaderBg   = Set-Bg 15 23 42       # #0F172A title bar fill
    BadgeOkBg  = Set-Bg 6 78 59        # #064E3B emerald badge
    BadgeErrBg = Set-Bg 127 29 29      # #7F1D1D crimson badge
}

# Exact terminal cell width (handles CJK double-width glyphs and strips ANSI CSI sequences)
function Get-DisplayWidth {
    param([string]$Text)
    if ([string]::IsNullOrEmpty($Text)) { return 0 }
    $clean = [System.Text.RegularExpressions.Regex]::Replace($Text, "$([char]27)\[[0-9;?]*[A-Za-z]", '')
    $width = 0
    for ($i = 0; $i -lt $clean.Length; $i++) {
        $cp = [int][char]$clean[$i]
        if (
            ($cp -ge 0x1100 -and $cp -le 0x115F) -or
            ($cp -ge 0x2E80 -and $cp -le 0x303E) -or
            ($cp -ge 0x3041 -and $cp -le 0x33FF) -or
            ($cp -ge 0x3400 -and $cp -le 0x4DBF) -or
            ($cp -ge 0x4E00 -and $cp -le 0x9FFF) -or
            ($cp -ge 0xA960 -and $cp -le 0xA97C) -or
            ($cp -ge 0xAC00 -and $cp -le 0xD7A3) -or
            ($cp -ge 0xF900 -and $cp -le 0xFAFF) -or
            ($cp -ge 0xFE10 -and $cp -le 0xFE6F) -or
            ($cp -ge 0xFF01 -and $cp -le 0xFF60) -or
            ($cp -ge 0xFFE0 -and $cp -le 0xFFE6)
        ) {
            $width += 2
        } else {
            $width += 1
        }
    }
    return $width
}

function Format-FitPlain {
    param(
        [string]$Text,
        [int]$MaxWidth
    )
    if ($MaxWidth -le 0) { return '' }
    if ([string]::IsNullOrEmpty($Text)) { return (' ' * $MaxWidth) }
    $w = Get-DisplayWidth $Text
    if ($w -le $MaxWidth) {
        return ($Text + (' ' * ($MaxWidth - $w)))
    }
    $target = [Math]::Max(0, $MaxWidth - 1)
    $sb = New-Object System.Text.StringBuilder
    $acc = 0
    for ($i = 0; $i -lt $Text.Length; $i++) {
        $ch = $Text[$i].ToString()
        $cw = Get-DisplayWidth $ch
        if (($acc + $cw) -gt $target) { break }
        [void]$sb.Append($ch)
        $acc += $cw
    }
    [void]$sb.Append([char]0x2026) # ellipsis
    $acc += 1
    if ($acc -lt $MaxWidth) {
        [void]$sb.Append((' ' * ($MaxWidth - $acc)))
    }
    return $sb.ToString()
}

function Format-PadStyled {
    param(
        [string]$StyledText,
        [int]$TargetWidth
    )
    $w = Get-DisplayWidth $StyledText
    if ($w -lt $TargetWidth) {
        return ($StyledText + (' ' * ($TargetWidth - $w)))
    }
    return $StyledText
}

function Get-CardWidth {
    $w = 92
    try {
        if (-not [Console]::IsOutputRedirected) {
            $winW = [Console]::WindowWidth
            if ($winW -ge 80) {
                $w = [Math]::Min($winW - 2, 96)
            } elseif ($winW -ge 64) {
                $w = $winW - 2
            }
        }
    } catch {
    }
    return $w
}

function Write-BoxTop([int]$Width, [string]$BorderColor) {
    $inner = $Width - 2
    return "  $BorderColor╭" + ('─' * $inner) + "╮$($Script:C.Reset)"
}

function Write-BoxMid([int]$Width, [string]$BorderColor) {
    $inner = $Width - 2
    return "  $BorderColor├" + ('─' * $inner) + "┤$($Script:C.Reset)"
}

function Write-BoxTitledTop([int]$Width, [string]$Title, [string]$BorderColor, [string]$TitleColor) {
    $inner = $Width - 2
    $prefix = "─ $Title "
    $pw = Get-DisplayWidth $prefix
    $rest = [Math]::Max(1, $inner - $pw)
    return "  $BorderColor╭─ $TitleColor$Title$BorderColor " + ('─' * $rest) + "╮$($Script:C.Reset)"
}

function Write-BoxBottom([int]$Width, [string]$BorderColor) {
    $inner = $Width - 2
    return "  $BorderColor╰" + ('─' * $inner) + "╯$($Script:C.Reset)"
}

function Write-BoxRow([int]$Width, [string]$InnerStyled, [string]$BorderColor, [string]$RowBg = '') {
    $innerWidth = $Width - 2
    $padded = Format-PadStyled $InnerStyled $innerWidth
    if ($RowBg) {
        return "  $BorderColor│$RowBg$padded$($Script:C.Reset)$BorderColor│$($Script:C.Reset)"
    }
    return "  $BorderColor│$($Script:C.Reset)$padded$BorderColor│$($Script:C.Reset)"
}

# Python 3.12 x64 auto-discovery
function Resolve-GuancePython {
    $candidates = New-Object System.Collections.Generic.List[string]
    if (-not [string]::IsNullOrWhiteSpace($env:GUANCE_PYTHON) -and (Test-Path -LiteralPath $env:GUANCE_PYTHON)) {
        [void]$candidates.Add($env:GUANCE_PYTHON)
    }
    $localPy312 = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (Test-Path -LiteralPath $localPy312) {
        [void]$candidates.Add($localPy312)
    }
    $pyLauncher = Get-Command 'py' -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $detected = (& $pyLauncher.Source -3.12 -c "import sys; print(sys.executable)" 2>$null | Select-Object -First 1)
            if (-not [string]::IsNullOrWhiteSpace($detected) -and (Test-Path -LiteralPath $detected.Trim())) {
                [void]$candidates.Add($detected.Trim())
            }
        } catch {
        }
    }
    $pathPy = Get-Command 'python' -ErrorAction SilentlyContinue
    if ($pathPy) {
        [void]$candidates.Add($pathPy.Source)
    }

    foreach ($exe in ($candidates | Select-Object -Unique)) {
        try {
            $ver = (& $exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')" 2>$null | Select-Object -First 1)
            if ($ver -and $ver.Trim().StartsWith('3.12.')) {
                return [PSCustomObject]@{
                    Exe     = $exe
                    Version = $ver.Trim()
                    Ok      = $true
                }
            }
        } catch {
        }
    }
    return [PSCustomObject]@{
        Exe     = ''
        Version = '未找到 3.12'
        Ok      = $false
    }
}

$Script:PyInfo = Resolve-GuancePython

# Read-only local status snapshot (milliseconds, zero network, zero plaintext secrets)
function Get-OpsStatus {
    $activeModel = '未激活'
    $activeOk = $false
    $activeFile = Join-Path $Script:RepoRoot 'local_data\models\active_model.json'
    if (Test-Path -LiteralPath $activeFile) {
        try {
            $doc = Get-Content -LiteralPath $activeFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($doc.model_id) {
                $activeModel = [string]$doc.model_id
                $activeOk = $true
            }
        } catch {
            $activeModel = '配置异常'
        }
    }

    $pubAuthText = '未配置 (按 2 录入)'
    $pubAuthOk = $false
    $savedRepo = ''
    $pubAuthFile = Join-Path $env:LOCALAPPDATA 'Guance\publisher\modelscope.json'
    if (Test-Path -LiteralPath $pubAuthFile) {
        try {
            $doc = Get-Content -LiteralPath $pubAuthFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $savedRepo = [string]$doc.repo_id
            $prot = [string]$doc.protection
            if ($savedRepo) {
                $protUpper = $prot.ToUpperInvariant()
                $pubAuthText = "$protUpper · $savedRepo"
                $pubAuthOk = $true
            }
        } catch {
            $pubAuthText = '凭据损坏'
        }
    }

    $hubText = '未生成'
    $hubOk = $false
    $hubFile = Join-Path $Script:RepoRoot 'local_data\config\model_hub.json'
    if (Test-Path -LiteralPath $hubFile) {
        try {
            $doc = Get-Content -LiteralPath $hubFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $prot = ''
            if ($doc.PSObject.Properties['protection']) { $prot = [string]$doc.protection }
            if ($doc.PSObject.Properties['payload'] -and $doc.payload) {
                if ($doc.payload.PSObject.Properties['repo_id'] -and $doc.payload.repo_id) {
                    $hubText = [string]$doc.payload.repo_id
                    $hubOk = $true
                } elseif ($doc.payload.PSObject.Properties['base_url'] -and $doc.payload.base_url) {
                    $hubText = [string]$doc.payload.base_url
                    $hubOk = $true
                }
            } elseif ($prot -and $prot -ne 'plain') {
                $hubText = "已封装 ($prot)"
                $hubOk = $true
            } elseif ($doc.PSObject.Properties['repo_id'] -and $doc.repo_id) {
                $hubText = [string]$doc.repo_id
                $hubOk = $true
            }
        } catch {
            $hubText = '配置异常'
        }
    }

    $emqxText = '未配置'
    $emqxOk = $false
    $emqxFile = Join-Path $Script:RepoRoot 'local_data\config\emqx_preset.json'
    if (Test-Path -LiteralPath $emqxFile) {
        try {
            $doc = Get-Content -LiteralPath $emqxFile -Raw -Encoding UTF8 | ConvertFrom-Json
            $prot = if ($doc.PSObject.Properties['protection']) { [string]$doc.protection } else { 'preset' }
            $emqxText = "已就绪 ($prot)"
            $emqxOk = $true
        } catch {
            $emqxText = '预设异常'
        }
    }

    $relText = '未构建'
    $relOk = $false
    $relExe = Join-Path $Script:RepoRoot 'release\Guance\Guance.exe'
    if (Test-Path -LiteralPath $relExe) {
        $fi = Get-Item -LiteralPath $relExe
        $ts = $fi.LastWriteTime.ToString('MM-dd HH:mm')
        $bundledCat = Join-Path $Script:RepoRoot 'release\Guance\_internal\data\models\catalog'
        $relHub = Join-Path $Script:RepoRoot 'release\Guance\config\model_hub.json'
        $hasBundled = (Test-Path -LiteralPath $bundledCat) -and (@(Get-ChildItem -LiteralPath $bundledCat -Directory -ErrorAction SilentlyContinue).Count -gt 0)
        if ($hasBundled) {
            $relText = "完整包 · $ts"
        } elseif (Test-Path -LiteralPath $relHub) {
            $relText = "瘦包(云端) · $ts"
        } else {
            $relText = "已构建 · $ts"
        }
        $relOk = $true
    }

    $replayCount = 0
    $replaysDir = Join-Path $Script:RepoRoot 'local_data\replays'
    if (Test-Path -LiteralPath $replaysDir) {
        try {
            $replayCount = [System.IO.Directory]::GetFiles($replaysDir, '*.json', [System.IO.SearchOption]::AllDirectories).Length
        } catch {
            $replayCount = 0
        }
    }
    $dbExists = Test-Path -LiteralPath (Join-Path $Script:RepoRoot 'local_data\data\guance.db')
    $dataText = "$replayCount 份牌谱" + $(if ($dbExists) { ' · DB 就绪' } else { ' · 无 DB' })

    return [PSCustomObject]@{
        ActiveModel = $activeModel
        ActiveOk    = $activeOk
        PubAuthText = $pubAuthText
        PubAuthOk   = $pubAuthOk
        SavedRepo   = $savedRepo
        HubText     = $hubText
        HubOk       = $hubOk
        EmqxText    = $emqxText
        EmqxOk      = $emqxOk
        RelText     = $relText
        RelOk       = $relOk
        DataText    = $dataText
        DataOk      = ($replayCount -gt 0 -or $dbExists)
    }
}

# Single Source of Truth: 4 groups, 12 operations
$Script:Tasks = @(
    [PSCustomObject]@{
        Key     = '1'
        Id      = 'publish'
        Group   = '模型分发 · Model Hub'
        Title   = '一键发布当前激活模型至魔搭'
        Desc    = '校验当前激活 ONNX 模型包，通过 Git LFS 推送至魔搭仓库，并自动更新零 Token 公开客户端配置。'
        Usage   = '.\ops.ps1 publish [--notes "版本说明"]'
        Confirm = $true
    }
    [PSCustomObject]@{
        Key     = '2'
        Id      = 'auth'
        Group   = '模型分发 · Model Hub'
        Title   = '安全录入 / 更新魔搭写权限令牌 (DPAPI)'
        Desc    = '无回显录入魔搭写权限令牌与默认仓库，以 Windows DPAPI 加密保存于 %LOCALAPPDATA%\Guance\publisher\。'
        Usage   = '.\ops.ps1 auth [--modelscope Hachikoo/guandan-model]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '3'
        Id      = 'auth-show'
        Group   = '模型分发 · Model Hub'
        Title   = '查看本机发布凭据与客户端源状态 (脱敏)'
        Desc    = '只读检查本机 DPAPI 发布凭据与 local_data\config\model_hub.json，绝不打印任何明文令牌。'
        Usage   = '.\ops.ps1 auth-show'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '4'
        Id      = 'pack-thin'
        Group   = '打包发版 · Release'
        Title   = '打包免模型瘦客户端 (--no-bundled-models)'
        Desc    = '构建不含 164MB 权重的纯瘦绿色版 release\Guance，自动内置 model_hub.json 与 emqx_preset.json。'
        Usage   = '.\ops.ps1 pack-thin [--dry-run]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '5'
        Id      = 'pack-full'
        Group   = '打包发版 · Release'
        Title   = '打包内置当前激活模型的完整绿色包'
        Desc    = '直接将当前已激活的本地 ONNX 模型一并打入 release\Guance\Guance.exe（离线可用）。'
        Usage   = '.\ops.ps1 pack-full [--dry-run]'
        Confirm = $true
    }
    [PSCustomObject]@{
        Key     = '6'
        Id      = 'pack-pt'
        Group   = '打包发版 · Release'
        Title   = '选择 .pt 权重自动转 ONNX 并打包'
        Desc    = '调用 scripts\pack_pt_release.py 选择 .pt 检查点，自动导出验证 ONNX 模型包并构建绿色版。'
        Usage   = '.\ops.ps1 pack-pt [--pt <path\to\best.pt>]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '7'
        Id      = 'emqx'
        Group   = '联机、数据与复盘 · Ops & Data'
        Title   = '查看 EMQX 联机预设 / 实测服务器连通性'
        Desc    = '检查双机协同 EMQX 预设脱敏摘要，或执行真实 TLS 握手与队友 E2EE Ping 连通探测。'
        Usage   = '.\ops.ps1 emqx [status | probe --ping]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '8'
        Id      = 'data'
        Group   = '联机、数据与复盘 · Ops & Data'
        Title   = '多机战绩数据状态 / 一键导出压缩包'
        Desc    = '查看本机与导入对局统计，或导出增量/全量数据压缩包供多台电脑无损合并。'
        Usage   = '.\ops.ps1 data [status | export | export --full]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = '9'
        Id      = 'review'
        Group   = '联机、数据与复盘 · Ops & Data'
        Title   = '增量分析本机最新实战回放 (match_review)'
        Desc    = '只读扫描 local_data\replays 新增对局，生成 L1 指标体检报告与分片复盘包（零写源文件）。'
        Usage   = '.\ops.ps1 review [--limit 20 --latest]'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = 'A'
        Id      = 'test'
        Group   = '质量验收与界面 · Verify & UI'
        Title   = '运行快速门禁与核心回归测试'
        Desc    = '顺序执行 py_compile/compileall、ModelHub、瘦包打包、架构边界测试及 git diff --check。'
        Usage   = '.\ops.ps1 test'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = 'B'
        Id      = 'smoke'
        Group   = '质量验收与界面 · Verify & UI'
        Title   = '运行深 / 浅双主题 --frozen-smoke 验收'
        Desc    = '在无头离屏模式（QT_QPA_PLATFORM=offscreen）验证深色与浅色主题 QML 冷启动零报错。'
        Usage   = '.\ops.ps1 smoke'
        Confirm = $false
    }
    [PSCustomObject]@{
        Key     = 'C'
        Id      = 'ui-preview'
        Group   = '质量验收与界面 · Verify & UI'
        Title   = '生成离屏 UI 预览截图 / 打开预览台'
        Desc    = '调用 scripts\preview_ui.py 批量导出深/浅主题关键场景 PNG，或启动交互式 UI 导演台。'
        Usage   = '.\ops.ps1 ui-preview [--interactive]'
        Confirm = $false
    }
)

function Format-StatusCell([string]$Label, [string]$Value, [bool]$IsOk, [int]$CellWidth) {
    $dot = if ($IsOk) { "$($Script:C.Green)●$($Script:C.Reset)" } else { "$($Script:C.Muted)○$($Script:C.Reset)" }
    $valColor = if ($IsOk) { $Script:C.Ice } else { $Script:C.Muted }
    $labelFit = Format-FitPlain $Label 8
    $maxVal = [Math]::Max(8, $CellWidth - 11)
    $valFit = Format-FitPlain $Value $maxVal
    return "$($Script:C.Muted)$labelFit$($Script:C.Reset) $dot $valColor$valFit$($Script:C.Reset)"
}

function Render-HeaderCard([int]$Width, $Status) {
    $inner = $Width - 2
    $lines = New-Object System.Collections.Generic.List[string]
    [void]$lines.Add((Write-BoxTop $Width $Script:C.Cyan))

    $leftTitle = "  $($Script:C.Bold)$($Script:C.Cyan)◈ GUANCE OPS CONSOLE$($Script:C.Reset)"
    $pyBadgeColor = if ($Script:PyInfo.Ok) { $Script:C.Green } else { $Script:C.Coral }
    $psLabel = if ($PSVersionTable.PSVersion.Major -ge 7) { "PS $($PSVersionTable.PSVersion.Major).$($PSVersionTable.PSVersion.Minor)" } else { "PS 5.1" }
    $rightMeta = "$pyBadgeColor● Python $($Script:PyInfo.Version)$($Script:C.Slate) · $($Script:C.Muted)$psLabel$($Script:C.Reset)  "
    $gap = [Math]::Max(1, $inner - (Get-DisplayWidth $leftTitle) - (Get-DisplayWidth $rightMeta))
    [void]$lines.Add((Write-BoxRow $Width ($leftTitle + (' ' * $gap) + $rightMeta) $Script:C.Cyan $Script:C.HeaderBg))
    [void]$lines.Add((Write-BoxMid $Width $Script:C.Slate))

    $sep = " $($Script:C.Slate)│$($Script:C.Reset) "
    $usable = $inner - 4 - 3
    $leftHalf = [Math]::Floor($usable / 2)
    $rightHalf = $usable - $leftHalf
    $r1 = '  ' + (Format-StatusCell '激活模型' $Status.ActiveModel $Status.ActiveOk $leftHalf) + $sep + (Format-StatusCell '魔搭凭据' $Status.PubAuthText $Status.PubAuthOk $rightHalf) + '  '
    $r2 = '  ' + (Format-StatusCell '客户端源' $Status.HubText $Status.HubOk $leftHalf) + $sep + (Format-StatusCell 'EMQX联机' $Status.EmqxText $Status.EmqxOk $rightHalf) + '  '
    $r3 = '  ' + (Format-StatusCell '绿色包' $Status.RelText $Status.RelOk $leftHalf) + $sep + (Format-StatusCell '本地数据' $Status.DataText $Status.DataOk $rightHalf) + '  '

    [void]$lines.Add((Write-BoxRow $Width $r1 $Script:C.Slate))
    [void]$lines.Add((Write-BoxRow $Width $r2 $Script:C.Slate))
    [void]$lines.Add((Write-BoxRow $Width $r3 $Script:C.Slate))
    [void]$lines.Add((Write-BoxBottom $Width $Script:C.Slate))
    return $lines
}

function Render-InteractiveFrame([int]$SelectedIndex, $Status, [string]$BannerNotice = '') {
    $width = Get-CardWidth
    $inner = $width - 2
    $buf = New-Object System.Collections.Generic.List[string]

    foreach ($l in (Render-HeaderCard $width $Status)) {
        [void]$buf.Add($l)
    }

    $currentGroup = ''
    for ($i = 0; $i -lt $Script:Tasks.Count; $i++) {
        $t = $Script:Tasks[$i]
        if ($t.Group -ne $currentGroup) {
            $currentGroup = $t.Group
            [void]$buf.Add('')
            [void]$buf.Add("    $($Script:C.Bold)$($Script:C.Teal)▸ $currentGroup$($Script:C.Reset)")
        }
        $isSel = ($i -eq $SelectedIndex)
        $idPad = Format-FitPlain $t.Id 11
        $titleMax = [Math]::Max(20, $width - 24)
        $titleFit = Format-FitPlain $t.Title $titleMax
        if ($isSel) {
            $rowInner = " $($Script:C.Bold)$($Script:C.Amber)▶ $($t.Key)$($Script:C.Reset)$($Script:C.FocusBg)  $($Script:C.Bold)$($Script:C.Cyan)$idPad$($Script:C.Reset)$($Script:C.FocusBg) $($Script:C.Bold)$($Script:C.Ice)$titleFit$($Script:C.Reset)"
            $rowPad = Format-PadStyled $rowInner ($width - 4)
            [void]$buf.Add("   $($Script:C.FocusBg)$rowPad$($Script:C.Reset)")
        } else {
            [void]$buf.Add("      $($Script:C.Amber)$($t.Key)$($Script:C.Reset)  $($Script:C.Cyan)$idPad$($Script:C.Reset) $($Script:C.Silver)$titleFit$($Script:C.Reset)")
        }
    }

    $selTask = $Script:Tasks[$SelectedIndex]
    [void]$buf.Add('')
    [void]$buf.Add((Write-BoxTitledTop $width "当前选中 · $($selTask.Id)" $Script:C.Slate $Script:C.Cyan))
    $descFit = Format-FitPlain $selTask.Desc ($inner - 4)
    $usageLabel = '快捷直达：'
    $usageFit = Format-FitPlain $selTask.Usage ($inner - 4 - (Get-DisplayWidth $usageLabel))
    [void]$buf.Add((Write-BoxRow $width ("  $($Script:C.Ice)$descFit$($Script:C.Reset)  ") $Script:C.Slate))
    [void]$buf.Add((Write-BoxRow $width ("  $($Script:C.Muted)$usageLabel$($Script:C.Amber)$usageFit$($Script:C.Reset)  ") $Script:C.Slate))
    [void]$buf.Add((Write-BoxBottom $width $Script:C.Slate))

    if (-not [string]::IsNullOrWhiteSpace($BannerNotice)) {
        [void]$buf.Add("   $BannerNotice")
    }
    [void]$buf.Add("   $($Script:C.Muted)[↑/↓] 移动   [Enter] 执行   [1-9/A-C] 快捷触发   [R] 刷新状态   [Q/Esc] 退出$($Script:C.Reset)")

    $sb = New-Object System.Text.StringBuilder
    [void]$sb.Append("$($Script:ESC)[H")
    foreach ($line in $buf) {
        [void]$sb.Append($line)
        [void]$sb.Append("$($Script:ESC)[K`n")
    }
    [void]$sb.Append("$($Script:ESC)[J")
    [Console]::Write($sb.ToString())
}

function Show-TaskList {
    $width = Get-CardWidth
    $status = Get-OpsStatus
    Write-Host ''
    foreach ($l in (Render-HeaderCard $width $status)) {
        Write-Host $l
    }

    $currentGroup = ''
    foreach ($t in $Script:Tasks) {
        if ($t.Group -ne $currentGroup) {
            $currentGroup = $t.Group
            Write-Host ''
            Write-Host "    $($Script:C.Bold)$($Script:C.Teal)▸ $currentGroup$($Script:C.Reset)"
        }
        $idPad = Format-FitPlain $t.Id 11
        Write-Host "      $($Script:C.Amber)$($t.Key)$($Script:C.Reset)  $($Script:C.Bold)$($Script:C.Cyan)$idPad$($Script:C.Reset) $($Script:C.Ice)$($t.Title)$($Script:C.Reset)"
        Write-Host "         $($Script:C.Muted)用法: $($t.Usage)$($Script:C.Reset)"
    }
    Write-Host ''
    Write-Host "  $($Script:C.Muted)提示: 直接运行 $($Script:C.Cyan).\ops.ps1$($Script:C.Muted) 进入方向键交互控制台；或 $($Script:C.Cyan).\ops.ps1 <命令> [透传参数]$($Script:C.Muted) 一行直达。$($Script:C.Reset)"
    Write-Host ''
}

function Require-Python {
    if (-not $Script:PyInfo.Ok) {
        Write-Host "`n  $($Script:C.Coral)✗ 未找到 Python 3.12 x64，请检查安装或设置 `$env:GUANCE_PYTHON。$($Script:C.Reset)"
        return $false
    }
    return $true
}

$Script:LastStepExitCode = 0
$Script:LastTaskExitCode = 0

function Invoke-StepProcess {
    param(
        [string]$Exe,
        [string[]]$ArgList,
        [hashtable]$EnvOverrides = @{},
        [string]$DisplayCmd = ''
    )
    if ([string]::IsNullOrWhiteSpace($DisplayCmd)) {
        $shownArgs = ($ArgList | ForEach-Object {
            if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
        }) -join ' '
        $DisplayCmd = "$(Split-Path $Exe -Leaf) $shownArgs"
    }
    Write-Host "  $($Script:C.Slate)❯$($Script:C.Reset) $($Script:C.Muted)$DisplayCmd$($Script:C.Reset)"

    $savedEnv = @{}
    foreach ($k in $EnvOverrides.Keys) {
        $savedEnv[$k] = [System.Environment]::GetEnvironmentVariable($k, 'Process')
        [System.Environment]::SetEnvironmentVariable($k, [string]$EnvOverrides[$k], 'Process')
    }
    Push-Location -LiteralPath $Script:RepoRoot
    try {
        $global:LASTEXITCODE = 0
        & $Exe @ArgList
        $rc = $global:LASTEXITCODE
        if ($null -eq $rc) { $rc = 0 }
        $Script:LastStepExitCode = [int]$rc
    } finally {
        Pop-Location
        foreach ($k in $savedEnv.Keys) {
            [System.Environment]::SetEnvironmentVariable($k, $savedEnv[$k], 'Process')
        }
    }
}

function Read-InlineChoice {
    param(
        [string]$Prompt,
        [string]$Default = '1'
    )
    Write-Host -NoNewline "  $($Script:C.Cyan)$Prompt$($Script:C.Reset) "
    $ans = Read-Host
    if ([string]::IsNullOrWhiteSpace($ans)) { return $Default }
    return $ans.Trim()
}

function Confirm-Action {
    param([string]$Message)
    Write-Host -NoNewline "  $($Script:C.Amber)⚠ $Message [Y/n]: $($Script:C.Reset)"
    $ans = Read-Host
    if ([string]::IsNullOrWhiteSpace($ans)) { return $true }
    return ($ans.Trim().ToLowerInvariant() -in @('y', 'yes'))
}

function Invoke-TaskById {
    param(
        [string]$TaskId,
        [string[]]$ExtraArgs = @(),
        [bool]$Interactive = $false
    )
    $Script:LastTaskExitCode = 0
    $py = $Script:PyInfo.Exe
    $normId = $TaskId.Trim().ToLowerInvariant()
    $task = $Script:Tasks | Where-Object { $_.Id -eq $normId } | Select-Object -First 1
    if ($null -eq $task) {
        Write-Host "`n  $($Script:C.Coral)✗ 未知命令：$TaskId$($Script:C.Reset)"
        Write-Host "  $($Script:C.Muted)运行 .\ops.ps1 list 查看全部可用命令。$($Script:C.Reset)`n"
        $Script:LastTaskExitCode = 2
        return
    }

    if (-not (Require-Python)) {
        $Script:LastTaskExitCode = 1
        return
    }

    $width = Get-CardWidth
    $bannerHead = "  $($Script:C.Bold)$($Script:C.Cyan)◈ $($task.Id)$($Script:C.Slate) · $($Script:C.Ice)$($task.Title)$($Script:C.Reset) "
    $ruleLen = [Math]::Max(4, $width - (Get-DisplayWidth $bannerHead) + 2)
    Write-Host ''
    Write-Host ($bannerHead + "$($Script:C.Slate)" + ('─' * $ruleLen) + "$($Script:C.Reset)")
    Write-Host ''

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $rc = 0

    switch ($normId) {
        'publish' {
            $cmdArgs = @('-B', 'scripts\publish_model_hub.py', '--publish-modelscope', '--use-active')
            if ($Interactive -and $ExtraArgs.Count -eq 0) {
                $note = Read-InlineChoice '版本说明 (可选，直接回车跳过):' ''
                if (-not [string]::IsNullOrWhiteSpace($note)) {
                    $cmdArgs += @('--notes', $note)
                }
                if (-not (Confirm-Action '确认校验当前激活模型并推送至魔搭 ModelScope？')) {
                    Write-Host "  $($Script:C.Muted)已取消发布。$($Script:C.Reset)"
                    $Script:LastTaskExitCode = 0
                    return
                }
            } elseif ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'auth' {
            $cmdArgs = @('-B', 'scripts\publish_model_hub.py', '--save-publisher-auth')
            if ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            } else {
                $st = Get-OpsStatus
                $defaultRepo = if ($st.SavedRepo) { $st.SavedRepo } else { 'Hachikoo/guandan-model' }
                $repo = Read-InlineChoice "魔搭仓库 [回车默认 $defaultRepo]:" $defaultRepo
                $cmdArgs += @('--modelscope', $repo)
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'auth-show' {
            Write-Host "  $($Script:C.Teal)[1/2] 本机 DPAPI 发布凭据状态$($Script:C.Reset)"
            Invoke-StepProcess -Exe $py -ArgList (@('-B', 'scripts\publish_model_hub.py', '--show-publisher-auth') + $ExtraArgs)
            $rc1 = $Script:LastStepExitCode
            Write-Host ''
            Write-Host "  $($Script:C.Teal)[2/2] 客户端远程模型源配置 (local_data\config\model_hub.json)$($Script:C.Reset)"
            $probeCode = "import json, sys; from pathlib import Path; sys.path.insert(0, str(Path('src').resolve())); from guance.config import app_base_dir, app_paths; from guance.infrastructure.model.hub_preset import load_model_hub_preset, redact_model_hub_config; cfg = load_model_hub_preset(app_paths(), app_base_dir=app_base_dir()); print(json.dumps(redact_model_hub_config(cfg), ensure_ascii=False, indent=2))"
            Invoke-StepProcess -Exe $py -ArgList @('-B', '-c', $probeCode) -DisplayCmd 'python -B -c <redact_model_hub_config>'
            $rc2 = $Script:LastStepExitCode
            $rc = if ($rc1 -ne 0) { $rc1 } else { $rc2 }
        }

        'pack-thin' {
            $cmdArgs = @('-B', 'scripts\pack_pt_release.py', '--no-bundled-models')
            if ($Interactive -and $ExtraArgs.Count -eq 0) {
                Write-Host "  $($Script:C.Silver)[1] 正式构建免模型瘦包 (默认)   [2] 仅预演检查 (--dry-run)   [0] 返回$($Script:C.Reset)"
                $pick = Read-InlineChoice '请选择 [1/2/0]:' '1'
                if ($pick -eq '0') { $Script:LastTaskExitCode = 0; return }
                if ($pick -eq '2') { $cmdArgs += '--dry-run' }
            } elseif ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'pack-full' {
            $cmdArgs = @('-B', 'scripts\pack_pt_release.py', '--use-active')
            if ($Interactive -and $ExtraArgs.Count -eq 0) {
                if (-not (Confirm-Action '确认构建内置当前激活模型的完整绿色版 release\Guance？')) {
                    Write-Host "  $($Script:C.Muted)已取消打包。$($Script:C.Reset)"
                    $Script:LastTaskExitCode = 0
                    return
                }
            } elseif ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'pack-pt' {
            $cmdArgs = @('-B', 'scripts\pack_pt_release.py') + $ExtraArgs
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'emqx' {
            $cmdArgs = @('-B', 'scripts\emqx_preset.py')
            if ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            } elseif ($Interactive) {
                Write-Host "  $($Script:C.Silver)[1] 查看脱敏预设摘要 (默认)   [2] 实测 TLS 连通与队友探测 (probe --ping)   [0] 返回$($Script:C.Reset)"
                $pick = Read-InlineChoice '请选择 [1/2/0]:' '1'
                if ($pick -eq '0') { $Script:LastTaskExitCode = 0; return }
                if ($pick -eq '2') { $cmdArgs += @('probe', '--ping') } else { $cmdArgs += 'status' }
            } else {
                $cmdArgs += 'status'
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'data' {
            $cmdArgs = @('-B', 'scripts\data_transfer.py')
            if ($ExtraArgs.Count -gt 0) {
                $cmdArgs += $ExtraArgs
            } elseif ($Interactive) {
                Write-Host "  $($Script:C.Silver)[1] 查看本机数据统计 (默认)   [2] 增量导出压缩包 (export)   [3] 全量导出 (export --full)   [0] 返回$($Script:C.Reset)"
                $pick = Read-InlineChoice '请选择 [1/2/3/0]:' '1'
                if ($pick -eq '0') { $Script:LastTaskExitCode = 0; return }
                switch ($pick) {
                    '2' { $cmdArgs += 'export' }
                    '3' { $cmdArgs += @('export', '--full') }
                    default { $cmdArgs += 'status' }
                }
            } else {
                $cmdArgs += 'status'
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'review' {
            $knownSubs = @('analyze', 'import-a', 'build-b', 'import-b-blind', 'reveal-b', 'import-b-reveal', 'finalize', 'compare', 'status')
            if ($ExtraArgs.Count -gt 0 -and ($knownSubs -contains $ExtraArgs[0].ToLowerInvariant())) {
                $cmdArgs = @('-B', '-m', 'tools.match_review') + $ExtraArgs
            } else {
                $cmdArgs = @('-B', '-m', 'tools.match_review', 'analyze', '--new') + $ExtraArgs
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }

        'test' {
            Write-Host "  $($Script:C.Teal)[1/3] 字节码静态检查 (compileall)$($Script:C.Reset)"
            Invoke-StepProcess -Exe $py -ArgList @('-B', '-m', 'compileall', '-q', 'src', 'scripts', 'tools\match_review')
            $rc = $Script:LastStepExitCode
            if ($rc -eq 0) {
                Write-Host ''
                Write-Host "  $($Script:C.Teal)[2/3] 核心回归测试 (ModelHub / 瘦包 / 架构边界)$($Script:C.Reset)"
                $pytestTargets = @(
                    'tests\model\test_model_hub_sync.py',
                    'tests\acceptance\test_pack_pt_release.py',
                    'tests\architecture\test_import_boundaries.py'
                )
                if ($ExtraArgs.Count -gt 0) { $pytestTargets = $ExtraArgs }
                Invoke-StepProcess -Exe $py -ArgList (@('-B', '-m', 'pytest', '-q') + $pytestTargets)
                $rc = $Script:LastStepExitCode
            }
            if ($rc -eq 0) {
                Write-Host ''
                Write-Host "  $($Script:C.Teal)[3/3] 空白与行尾卫生检查 (git diff --check)$($Script:C.Reset)"
                $gitCmd = Get-Command 'git' -ErrorAction SilentlyContinue
                if ($gitCmd) {
                    Invoke-StepProcess -Exe $gitCmd.Source -ArgList @('diff', '--check')
                    $rc = $Script:LastStepExitCode
                }
            }
        }

        'smoke' {
            $smokeEnv = @{
                QT_QPA_PLATFORM = 'offscreen'
                PYTHONPATH      = 'src'
            }
            Write-Host "  $($Script:C.Teal)[1/2] Dark 深色主题 --frozen-smoke$($Script:C.Reset)"
            Invoke-StepProcess -Exe $py -ArgList (@('-B', '-m', 'guance', '--frozen-smoke', '--theme', 'dark') + $ExtraArgs) -EnvOverrides $smokeEnv
            $rc = $Script:LastStepExitCode
            if ($rc -eq 0) {
                Write-Host ''
                Write-Host "  $($Script:C.Teal)[2/2] Light 浅色主题 --frozen-smoke$($Script:C.Reset)"
                Invoke-StepProcess -Exe $py -ArgList (@('-B', '-m', 'guance', '--frozen-smoke', '--theme', 'light') + $ExtraArgs) -EnvOverrides $smokeEnv
                $rc = $Script:LastStepExitCode
            }
        }

        'ui-preview' {
            $cmdArgs = @('-B', 'scripts\preview_ui.py')
            if ($ExtraArgs.Count -gt 0) {
                if ($ExtraArgs.Count -eq 1 -and $ExtraArgs[0] -eq '--interactive') {
                    # launch interactive director console
                } else {
                    $cmdArgs += $ExtraArgs
                }
            } elseif ($Interactive) {
                Write-Host "  $($Script:C.Silver)[1] 导出深/浅离屏 PNG 矩阵至 build\ui_preview_shots (默认)   [2] 打开交互式预览台   [0] 返回$($Script:C.Reset)"
                $pick = Read-InlineChoice '请选择 [1/2/0]:' '1'
                if ($pick -eq '0') { $Script:LastTaskExitCode = 0; return }
                if ($pick -ne '2') { $cmdArgs += @('--dump-screenshots', 'build\ui_preview_shots') }
            } else {
                $cmdArgs += @('--dump-screenshots', 'build\ui_preview_shots')
            }
            Invoke-StepProcess -Exe $py -ArgList $cmdArgs
            $rc = $Script:LastStepExitCode
        }
    }

    $sw.Stop()
    $sec = '{0:N2}s' -f $sw.Elapsed.TotalSeconds
    Write-Host ''
    if ($rc -eq 0) {
        Write-Host "  $($Script:C.BadgeOkBg)$($Script:C.Bold)$($Script:C.Green) ✓ 完成 $($Script:C.Reset) $($Script:C.Ice)$($task.Id)$($Script:C.Reset) $($Script:C.Muted)(耗时 $sec · exit=0)$($Script:C.Reset)"
    } else {
        Write-Host "  $($Script:C.BadgeErrBg)$($Script:C.Bold)$($Script:C.Coral) ✗ 失败 $($Script:C.Reset) $($Script:C.Ice)$($task.Id)$($Script:C.Reset) $($Script:C.Muted)(耗时 $sec · exit=$rc)$($Script:C.Reset)"
    }
    $Script:LastTaskExitCode = [int]$rc
}

function Start-InteractiveConsole {
    if ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected) {
        Show-TaskList
        return 0
    }
    Enable-VirtualTerminal

    $selected = 0
    $status = Get-OpsStatus
    $notice = ''

    try {
        [Console]::Write("$($Script:ESC)[?25l$($Script:ESC)[2J$($Script:ESC)[H")
        while ($true) {
            Render-InteractiveFrame -SelectedIndex $selected -Status $status -BannerNotice $notice
            $notice = ''
            $keyInfo = [Console]::ReadKey($true)
            $k = $keyInfo.Key
            $ch = [string]$keyInfo.KeyChar

            if ($k -eq [ConsoleKey]::UpArrow -or $ch -eq 'k' -or $ch -eq 'K') {
                $selected = ($selected - 1 + $Script:Tasks.Count) % $Script:Tasks.Count
                continue
            }
            if ($k -eq [ConsoleKey]::DownArrow -or $ch -eq 'j' -or $ch -eq 'J') {
                $selected = ($selected + 1) % $Script:Tasks.Count
                continue
            }
            if ($k -eq [ConsoleKey]::Home) {
                $selected = 0
                continue
            }
            if ($k -eq [ConsoleKey]::End) {
                $selected = $Script:Tasks.Count - 1
                continue
            }
            if ($ch -eq 'r' -or $ch -eq 'R') {
                $Script:PyInfo = Resolve-GuancePython
                $status = Get-OpsStatus
                $notice = "$($Script:C.Green)✓ 状态已刷新 ($(Get-Date -Format 'HH:mm:ss'))$($Script:C.Reset)"
                continue
            }
            if ($k -eq [ConsoleKey]::Escape -or $ch -eq 'q' -or $ch -eq 'Q') {
                break
            }

            $triggerIndex = -1
            if ($k -eq [ConsoleKey]::Enter) {
                $triggerIndex = $selected
            } elseif (-not [string]::IsNullOrWhiteSpace($ch)) {
                $upper = $ch.ToUpperInvariant()
                for ($i = 0; $i -lt $Script:Tasks.Count; $i++) {
                    if ($Script:Tasks[$i].Key -eq $upper) {
                        $selected = $i
                        $triggerIndex = $i
                        break
                    }
                }
            }

            if ($triggerIndex -ge 0) {
                [Console]::Write("$($Script:ESC)[?25h$($Script:ESC)[2J$($Script:ESC)[H")
                $chosen = $Script:Tasks[$triggerIndex]
                $exitCode = 0
                try {
                    Invoke-TaskById -TaskId $chosen.Id -Interactive $true
                    $exitCode = $Script:LastTaskExitCode
                } catch {
                    Write-Host "  $($Script:C.Coral)✗ 执行异常：$($_.Exception.Message)$($Script:C.Reset)"
                    $exitCode = 1
                }
                Write-Host ''
                Write-Host -NoNewline "  $($Script:C.Muted)按任意键返回控制台...$($Script:C.Reset)"
                [void][Console]::ReadKey($true)
                $status = Get-OpsStatus
                $notice = if ($exitCode -eq 0) {
                    "$($Script:C.Green)✓ 上次任务 $($chosen.Id) 执行成功$($Script:C.Reset)"
                } else {
                    "$($Script:C.Coral)✗ 上次任务 $($chosen.Id) 退出码 $exitCode$($Script:C.Reset)"
                }
                [Console]::Write("$($Script:ESC)[?25l$($Script:ESC)[2J$($Script:ESC)[H")
            }
        }
    } finally {
        [Console]::Write("$($Script:ESC)[?25h$($Script:C.Reset)")
    }
    [Console]::Write("$($Script:ESC)[2J$($Script:ESC)[H")
    return 0
}

# Main entry dispatch
Enable-VirtualTerminal
if ([string]::IsNullOrWhiteSpace($Command)) {
    $exitCode = Start-InteractiveConsole
    exit $exitCode
}

$cmdLower = $Command.Trim().ToLowerInvariant()
if ($cmdLower -in @('list', 'help', '-h', '--help', '-?', '-l', '--list')) {
    Show-TaskList
    exit 0
}

Invoke-TaskById -TaskId $cmdLower -ExtraArgs $PassThruArgs -Interactive $false
exit $Script:LastTaskExitCode
