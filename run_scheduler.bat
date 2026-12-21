@echo off
cd /d "%~dp0"
echo ============================================================
echo  Indian Stock Analyzer - Daily Scheduler (15:35 IST Mon-Fri)
echo  Analysis Only - No Trades Placed
echo ============================================================
python main.py --schedule
pause
