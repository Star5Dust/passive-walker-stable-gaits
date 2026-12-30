@echo off
setlocal
set "base=%~dp0"
python -B "%base%e1.py" || exit /b 1
echo Mutation tests > "%base%tests.log"
call :test hash SHA-256 || exit /b 1
call :test H2 "H target" || exit /b 1
call :test limit "class limit" || exit /b 1
type "%base%tests.log"
exit /b 0
:test
python -B "%base%e1.py" %1 >nul 2>"%base%failure.log"
set "status=%errorlevel%"
if %status% equ 0 exit /b 1
findstr /C:"AssertionError: %~2" "%base%failure.log" >nul || exit /b 1
echo %1 exit=%status% AssertionError: %~2 >> "%base%tests.log"
del "%base%failure.log"
exit /b 0
