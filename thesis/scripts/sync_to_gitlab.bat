@echo off
:: Mirrors the published code into the GitLab repository (see sync_to_gitlab.py).
:: Pass another destination folder as the first argument to try it out without touching the GitLab clone.
setlocal
cd /d "%~dp0..\.."
.venv\Scripts\python thesis\scripts\sync_to_gitlab.py %*
pause
