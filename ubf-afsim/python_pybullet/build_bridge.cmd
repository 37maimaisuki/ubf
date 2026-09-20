@echo off
setlocal
set "ADAPTER=%~dp0"
set "PROJECT=%ADAPTER%.."
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
set "XML=%PROJECT%\..\afsim-2.9.0-win64\swdev\BUILD\3rd_party\tinyxml2-7.1.0-x64-vs2017"
if not exist "%VS%" exit /b 1
if not exist "%XML%\include\tinyxml2.h" exit /b 1
call "%VS%" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
if not exist "%ADAPTER%build" mkdir "%ADAPTER%build"
pushd "%ADAPTER%build"
cl /nologo /std:c++14 /EHsc /W4 /permissive- /O2 /I"%PROJECT%\src" /I"%XML%\include" "%PROJECT%\src\ubf_core.cpp" "%ADAPTER%bridge.cpp" /Fe:ubf_bridge.exe /link /LIBPATH:"%XML%\lib" tinyxml2.lib
if errorlevel 1 goto failed
copy /Y "%XML%\bin\tinyxml2.dll" . >nul
if errorlevel 1 goto failed
popd
exit /b 0
:failed
popd
exit /b 1
