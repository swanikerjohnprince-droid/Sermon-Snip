@echo off
setlocal enabledelayedexpansion

echo Downloading D-FINE nano ONNX model for Sermon-Snip reframing...
echo.

:: Destination: C:\Users\John Swaniker\SermonSnip\models\dfine-nano.onnx
set "MODEL_DIR=%USERPROFILE%\SermonSnip\models"
set "MODEL_PATH=%MODEL_DIR%\dfine-nano.onnx"
set "MODEL_URL=https://huggingface.co/onnx-community/dfine-nano-coco-ONNX/resolve/main/onnx/model.onnx"

if exist "%MODEL_PATH%" (
    echo Model already exists: %MODEL_PATH%
    goto :done
)

:: Create the models directory
if not exist "%MODEL_DIR%" (
    mkdir "%MODEL_DIR%"
    if errorlevel 1 (
        echo ERROR: Failed to create directory %MODEL_DIR%
        goto :end
    )
)

echo Downloading to: %MODEL_PATH%
echo Source: %MODEL_URL%
echo.

:: Use PowerShell to download with progress
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$url = '%MODEL_URL%';" ^
    "$path = '%MODEL_PATH%';" ^
    "$request = [System.Net.HttpWebRequest]::Create($url);" ^
    "$request.UserAgent = 'Sermon-Snip/1.0';" ^
    "$response = $request.GetResponse();" ^
    "$total = [int]$response.Headers.Get('Content-Length');" ^
    "$stream = $response.GetResponseStream();" ^
    "$file = [System.IO.File]::Create($path);" ^
    "$buffer = New-Object byte[] 65536;" ^
    "$downloaded = 0;" ^
    "while (($read = $stream.Read($buffer, 0, $buffer.Length)) -gt 0) {" ^
    "  $file.Write($buffer, 0, $read);" ^
    "  $downloaded += $read;" ^
    "  if ($total -gt 0) {" ^
    "    $pct = [math]::Round($downloaded / $total * 100, 1);" ^
    "    $mb = [math]::Round($downloaded / 1MB, 1);" ^
    "    $totalMB = [math]::Round($total / 1MB, 1);" ^
    "    Write-Progress -Activity 'Downloading D-FINE nano' -Status ('{0} MB / {1} MB ({2}%)' -f $mb, $totalMB, $pct) -PercentComplete $pct;" ^
    "  }" ^
    "}" ^
    "$file.Close();" ^
    "$stream.Close();" ^
    "$response.Close();" ^
    "if ($total -gt 0) { Write-Host ('Done: {0} ({1} MB)' -f $path, ([math]::Round((Get-Item $path).Length / 1MB, 1))) } else { Write-Host ('Done: ' + $path) }

if errorlevel 1 (
    echo ERROR: Download failed.
    goto :end
)

:done
echo.
echo Model ready: %MODEL_PATH%
echo Sermon-Snip will detect it automatically on next launch.
:end
pause
