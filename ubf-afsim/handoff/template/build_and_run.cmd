@echo off
setlocal
set "TEMPLATE_DIR=%~dp0"
set "PROJECT_DIR=%TEMPLATE_DIR%..\.."
set "VS_DEV_CMD=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
set "TINYXML2=%PROJECT_DIR%\..\afsim-2.9.0-win64\swdev\BUILD\3rd_party\tinyxml2-7.1.0-x64-vs2017"
set "OUTPUT=%TEMPLATE_DIR%build"
if not exist "%VS_DEV_CMD%" exit /b 1
if not exist "%TINYXML2%\include\tinyxml2.h" exit /b 1
call "%VS_DEV_CMD%" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
if not exist "%OUTPUT%" mkdir "%OUTPUT%"
pushd "%OUTPUT%"
cl /nologo /std:c++14 /EHsc /W4 /permissive- /O2 ^
 /I"%PROJECT_DIR%\src" /I"%TINYXML2%\include" ^
 "%PROJECT_DIR%\src\ubf_core.cpp" "%TEMPLATE_DIR%demo.cpp" ^
 /Fe:"%OUTPUT%\logging_demo.exe" ^
 /link /LIBPATH:"%TINYXML2%\lib" tinyxml2.lib
if errorlevel 1 goto failed
copy /Y "%TINYXML2%\bin\tinyxml2.dll" "%OUTPUT%\tinyxml2.dll" >nul
if errorlevel 1 goto failed
"%OUTPUT%\logging_demo.exe" "%TEMPLATE_DIR%model.xml" > "%TEMPLATE_DIR%verification.log" 2>&1
if errorlevel 1 goto failed
type "%TEMPLATE_DIR%verification.log"
popd
exit /b 0
:failed
popd
exit /b 1
