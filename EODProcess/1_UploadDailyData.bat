@echo off
title 1 Upload Daily Data
cd /d "%~dp0"
python upload_daily_data.py
echo.
pause
