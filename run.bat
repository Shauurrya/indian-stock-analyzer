@echo off
cd /d "%~dp0"
echo ============================================================
echo  Indian Stock Analyzer - Analysis Only - No Trades Placed
echo ============================================================
python main.py %*
pause
