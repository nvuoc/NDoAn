@echo off
setlocal
pushd "%~dp0" || exit /b 1
"runtime\python\python.exe" -E -s -B -X utf8 -m core.launcher %*
set "booking_exit=%errorlevel%"
popd
exit /b %booking_exit%
