@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
if %errorlevel% neq 0 exit /b 1

set "PATH=C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;C:\Program Files\Microsoft Visual Studio\18\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"

if not exist build_amd (
    cmake -B build_amd -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_AMD=ON
    if %errorlevel% neq 0 exit /b 1
)

cmake --build build_amd --config Release -j 16
if %errorlevel% neq 0 exit /b 1

if exist build_amd\moecher.exe (
    copy /y build_amd\moecher.exe moecher-amd.exe >nul
    echo [INFO] Copied build_amd\moecher.exe to moecher-amd.exe.
)
if exist build_amd\MinnieTheMoEcher.exe (
    copy /y build_amd\MinnieTheMoEcher.exe MinnieTheMoEcher.exe >nul
    echo [INFO] Copied build_amd\MinnieTheMoEcher.exe to MinnieTheMoEcher.exe.
)

echo [SUCCESS] AMD build completed successfully!

