@echo off
REM One-click update of AnalystViewTracker.xlsx [AnalystsReco] without Claude.
REM Finds reports in the two newest quarter folders that have no sheet row yet, extracts them,
REM and appends the clean ones WHITE (not yet checked). Reports it cannot read cleanly are held back.
REM Close the workbook in Excel first. A backup is taken before every write.
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
python run.py daily
echo.
echo Done. Open the workbook in Excel and save it once. Ask Claude to check the white rows.
pause
