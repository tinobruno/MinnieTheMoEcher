@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo ===============================================================================
echo   Starting Moecher Server with Official Qwen4-35B-A3B (16GB All-VRAM Pack)
echo   Web UI: http://localhost:8001
echo ===============================================================================
start "Moecher Qwen4 16G Server" /high moecher.exe --manifest models\qwen4_35b_a3b_16g\moecher_manifest.json --quiet

