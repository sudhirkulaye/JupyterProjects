@echo off
title Yahoo consensus - Saturday scheduled download
REM Run by the Windows task "YahooConsensus Saturday download" (Saturday 11:00). Downloads this week's consensus
REM only if it is not already downloaded or downloading. Log: YahooConsensus\Logs\download_<date>.log
setlocal
set "PY=%USERPROFILE%\anaconda3\python.exe"
set "CODE=C:\MyDocuments\03Business\02workspace\JupyterProjects\YahooFinance"
cd /d "%CODE%"
"%PY%" "%CODE%\yahoo_consensus_download.py" --if-not-started
echo.
echo This window closes in 10 minutes.
timeout /t 600 >nul