@echo off
echo ===================================================
echo Starting Nemotron Challenge Platform
echo ===================================================
echo.

cd %~dp0
echo Current directory: %CD%

echo Rebuilding frontend to include new Advanced Pipeline features...
cd frontend
call npm run build
cd ..

echo Installing backend dependencies...
python -m pip install -r backend/requirements.txt

echo Starting the backend server on port 8555...
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8555

pause
