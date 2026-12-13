@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
echo ===============================================================================
echo   Starting Moecher Server with Official Qwen4-35B-A3B (Q4_K 16GB Hybrid / 24GB)
echo   Web UI: http://localhost:8001
echo ===============================================================================
start "Moecher Qwen4 Q4_K Server" /high moecher.exe --manifest models\qwen4_35b_a3b_q4k\moecher_manifest.json --quiet

