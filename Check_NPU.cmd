<# : BlackboxMask NPU check - batch launcher (ASCII only above this line)
@echo off
setlocal
title BlackboxMask NPU Check
set "NPU_CHECK_SELF=%~f0"
set "NPU_CHECK_DIR=%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "iex ([IO.File]::ReadAllText($env:NPU_CHECK_SELF, [Text.Encoding]::UTF8))"
set "RC=%ERRORLEVEL%"
echo.
pause
exit /b %RC%
#>

# ---------------------------------------------------------------------------
# BlackboxMask NPU 확인 도구 (단독 실행용, 설치 불필요)
# Windows 장치 목록에서 NPU 하드웨어와 드라이버 상태만 확인합니다.
# 종료 코드: 0 = Intel NPU 사용 가능, 1 = Intel NPU 있으나 드라이버/상태 문제,
#            2 = 지원하지 않는 NPU(AMD/Qualcomm 등)만 있음, 3 = NPU 없음
# ---------------------------------------------------------------------------
$ErrorActionPreference = 'SilentlyContinue'
$report = New-Object System.Collections.Generic.List[string]
function Say([string]$text = '', [string]$color = 'Gray') {
    Write-Host $text -ForegroundColor $color
    $report.Add($text)
}

# 알려진 NPU PCI ID
$intelNpuIds = @{
    '7D1D' = 'Meteor Lake (Core Ultra 시리즈 1)'
    'AD1D' = 'Arrow Lake (Core Ultra 200S/H)'
    '643E' = 'Lunar Lake (Core Ultra 200V)'
    'B03E' = 'Panther Lake (Core Ultra 시리즈 3)'
}
$amdNpuIds = @('1502', '17F0')

$problemCodes = @{
    1  = '장치 구성이 올바르지 않음'
    3  = '드라이버 손상 또는 메모리 부족'
    10 = '장치를 시작할 수 없음'
    18 = '드라이버 재설치 필요'
    22 = '장치가 사용 안 함으로 설정됨 (장치 관리자에서 사용 설정 필요)'
    24 = '장치가 없거나 제대로 동작하지 않음'
    28 = '드라이버가 설치되지 않음'
    31 = '드라이버를 로드할 수 없음'
    43 = '장치가 문제를 보고하여 중지됨'
    45 = '현재 연결되어 있지 않음'
    52 = '드라이버 디지털 서명 확인 실패'
}

$os  = Get-CimInstance Win32_OperatingSystem
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$cs  = Get-CimInstance Win32_ComputerSystem

Say '=================================================='
Say ' BlackboxMask NPU 확인 도구' 'Cyan'
Say '=================================================='
Say ("검사 시각 : {0}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
Say ("PC 이름   : {0}" -f $env:COMPUTERNAME)
Say ("제조사/모델: {0} / {1}" -f $cs.Manufacturer, $cs.Model)
Say ("Windows   : {0} (빌드 {1}, {2})" -f $os.Caption, $os.BuildNumber, $env:PROCESSOR_ARCHITECTURE)
Say ("CPU       : {0}" -f ($cpu -replace '\s+', ' ').Trim())
Say ''

# 드라이버 문제가 있는 장치까지 포함해 전체 장치를 조회
$all = @(Get-CimInstance Win32_PnPEntity)
$candidates = @($all | Where-Object {
    $id = [string]$_.DeviceID
    $hw = ($_.HardwareID -join ' ')
    $_.PNPClass -eq 'ComputeAccelerator' -or
    # \b 경계 필수: -match는 대소문자 무시라 'Input'(예: Microsoft Input Configuration Device)이 'NPU'에 걸림
    $_.Name -match '\bNPU\b|AI Boost|Neural Processing|Hexagon' -or
    "$id $hw" -match 'VEN_8086&DEV_(7D1D|AD1D|643E|B03E)' -or
    "$id $hw" -match 'VEN_1022&DEV_(1502|17F0)'
})

$drivers = @{}
if ($candidates.Count -gt 0) {
    $ids = $candidates | ForEach-Object { $_.DeviceID }
    Get-CimInstance Win32_PnPSignedDriver | Where-Object { $ids -contains $_.DeviceID } |
        ForEach-Object { $drivers[$_.DeviceID] = $_ }
}

$intelOk = @(); $intelBad = @(); $other = @()
$index = 0
foreach ($dev in $candidates) {
    $index++
    $text = "$($dev.DeviceID) $($dev.HardwareID -join ' ')"
    $vendor = '기타'; $family = ''
    if ($text -match 'VEN_8086&DEV_([0-9A-F]{4})') {
        $vendor = 'Intel'
        if ($intelNpuIds.ContainsKey($Matches[1])) { $family = $intelNpuIds[$Matches[1]] }
    } elseif ($text -match 'VEN_1022' -or $dev.Manufacturer -match 'AMD|Advanced Micro') {
        $vendor = 'AMD'
    } elseif ($text -match 'QCOM|VEN_17CB' -or $dev.Manufacturer -match 'Qualcomm') {
        $vendor = 'Qualcomm'
    } elseif ($dev.Manufacturer -match 'Intel' -or $dev.Name -match 'Intel') {
        $vendor = 'Intel'
    }

    $code = [int]$dev.ConfigManagerErrorCode
    $drv = $drivers[$dev.DeviceID]

    Say ("[NPU 장치 {0}]" -f $index) 'Yellow'
    Say ("  이름      : {0}" -f $dev.Name)
    Say ("  제조사    : {0}{1}" -f $vendor, $(if ($family) { " - $family" } else { '' }))
    Say ("  장치 ID   : {0}" -f $dev.DeviceID)
    if ($drv) {
        Say ("  드라이버  : {0} ({1})" -f $drv.DriverVersion, $(if ($drv.DriverDate) { $drv.DriverDate.ToString('yyyy-MM-dd') } else { '날짜 없음' }))
    } else {
        Say  "  드라이버  : (정보 없음)"
    }
    if ($code -eq 0) {
        Say  "  상태      : 정상 동작" 'Green'
    } else {
        $desc = if ($problemCodes.ContainsKey($code)) { $problemCodes[$code] } else { '알 수 없는 문제' }
        Say ("  상태      : 문제 있음 - 코드 {0}: {1}" -f $code, $desc) 'Red'
    }
    Say ''

    if ($vendor -eq 'Intel') {
        if ($code -eq 0) { $intelOk += $dev } else { $intelBad += $dev }
    } else {
        $other += $dev
    }
}

if ($candidates.Count -eq 0) {
    Say '장치 목록에서 NPU를 찾지 못했습니다.'
    Say ''
}

Say '--------------------------------------------------'
if ($intelOk.Count -gt 0) {
    $exitCode = 0
    Say '판정: [가능] Intel NPU가 있으며 정상 동작 중입니다.' 'Green'
    Say '      BlackboxMask의 NPU 모드 테스트 대상입니다.'
    Say '      (실제 모델 실행 여부는 BlackboxMask 폴더의 Install_NPU.cmd 실행 후'
    Say '       Diagnose.cmd로 최종 확인합니다.)'
} elseif ($intelBad.Count -gt 0) {
    $exitCode = 1
    Say '판정: [조치 필요] Intel NPU 하드웨어는 있으나 정상 동작하지 않습니다.' 'Yellow'
    Say '      PC 제조사 또는 Intel 사이트에서 "Intel NPU Driver"를 설치/업데이트하고,'
    Say '      장치 관리자에서 "신경망 처리 장치(Neural processors)" 항목을 확인하세요.'
} elseif ($other.Count -gt 0) {
    $exitCode = 2
    Say '판정: [미지원] NPU는 있지만 Intel NPU가 아닙니다 (AMD/Qualcomm 등).' 'Yellow'
    Say '      BlackboxMask는 Intel AI Boost NPU만 지원합니다. CPU 모드로 테스트하세요.'
} else {
    $exitCode = 3
    if ($cpu -match 'Core\(TM\) Ultra|Core Ultra') {
        Say '판정: [확인 필요] CPU가 Core Ultra이지만 NPU 장치가 보이지 않습니다.' 'Yellow'
        Say '      BIOS에서 NPU가 꺼져 있거나 드라이버가 설치되지 않았을 수 있습니다.'
        Say '      (Core Ultra 일부 모델은 NPU가 없을 수 있습니다.)'
    } else {
        Say '판정: [없음] 이 PC에는 NPU가 없습니다. BlackboxMask는 CPU 모드로 동작합니다.' 'White'
    }
}
Say '--------------------------------------------------'

# 결과 파일 저장: 이 파일과 같은 폴더 -> 바탕화면 -> TEMP 순서로 시도
$name = 'NPU_Check_{0}_{1}.txt' -f $env:COMPUTERNAME, (Get-Date -Format 'yyyyMMdd_HHmmss')
$saved = $null
foreach ($dir in @($env:NPU_CHECK_DIR, [Environment]::GetFolderPath('Desktop'), $env:TEMP)) {
    if (-not $dir) { continue }
    $path = Join-Path $dir $name
    try {
        $report | Out-File -FilePath $path -Encoding UTF8 -ErrorAction Stop
        $saved = $path; break
    } catch { }
}
Write-Host ''
if ($saved) {
    Write-Host "결과 파일: $saved" -ForegroundColor Cyan
    Write-Host '이 파일을 담당자에게 보내 주세요.'
} else {
    Write-Host '결과 파일을 저장하지 못했습니다. 이 창을 캡처해서 보내 주세요.' -ForegroundColor Red
}
exit $exitCode
