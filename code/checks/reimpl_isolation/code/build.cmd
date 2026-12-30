@echo off
setlocal
set TMP=%CD%
set TEMP=%CD%
where cl.exe >nul 2>&1 || (echo Run this script in an x64 Native Tools Command Prompt. & exit /b 1)
cl /nologo /O2 /fp:strict /EHsc /std:c++17 code\proof.cpp /Fo:code\proof.obj /Fe:code\proof.exe
