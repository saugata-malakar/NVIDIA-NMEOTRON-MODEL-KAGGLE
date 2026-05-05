@echo off
echo ===================================================
echo Pushing Nemotron Platform to GitHub...
echo ===================================================

cd %~dp0

echo Initializing Git repository...
git init

echo Setting GitHub Remote...
git remote add origin https://github.com/saugata-malakar/NVIDIA-NMEOTRON-MODEL-KAGGLE.git
git remote set-url origin https://github.com/saugata-malakar/NVIDIA-NMEOTRON-MODEL-KAGGLE.git

echo Fixing frontend submodule issue...
if exist "frontend\.git" (
    rmdir /S /Q "frontend\.git"
)

echo Staging all files...
git rm --cached frontend -f 2>nul
git add .

echo Committing...
git commit -m "Final Deployment: NVIDIA Nemotron Reasoning Platform (Full SFT/RL Pipeline)"

echo Pushing to GitHub main branch...
git branch -M main
git push -u origin main --force

echo.
echo ===================================================
echo DONE! The codebase is successfully on GitHub!
echo ===================================================
pause
