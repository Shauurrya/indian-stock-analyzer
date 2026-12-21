@echo off
cd /d "%~dp0"
echo ============================================================
echo  Indian Stock Analyzer Web UI - Analysis Only - No Trades
echo ============================================================
python web_app.py %*
pause
