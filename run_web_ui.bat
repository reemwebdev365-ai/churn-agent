@echo off
cd /d "%~dp0"
python -m pip install -r requirements-ui.txt
python -m flask --app web_ui.app run --debug
pause
