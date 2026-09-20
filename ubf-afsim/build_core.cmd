@echo off
setlocal
set "PROJECT_DIR=%~dp0"
set "VS_DEV_CMD=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
set "AFSIM_BUILD=%PROJECT_DIR%..\afsim-2.9.0-win64\swdev\BUILD"
set "TINYXML2=%AFSIM_BUILD%\3rd_party\tinyxml2-7.1.0-x64-vs2017"
set "OUTPUT=%PROJECT_DIR%build\core"

if exist "%VS_DEV_CMD%" goto vs_found
echo Visual Studio Build Tools not found
exit /b 1
:vs_found
if exist "%TINYXML2%\include\tinyxml2.h" goto xml_found
echo AFSIM tinyxml2 package not found
exit /b 1
:xml_found

call "%VS_DEV_CMD%" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
if not exist "%OUTPUT%" mkdir "%OUTPUT%"

cl /nologo /std:c++14 /EHsc /W4 /permissive- /O2 ^
  /I"%PROJECT_DIR%src" /I"%TINYXML2%\include" ^
  "%PROJECT_DIR%src\ubf_core.cpp" "%PROJECT_DIR%src\self_test.cpp" ^
  /Fe:"%OUTPUT%\ubf_core_self_test.exe" ^
  /link /LIBPATH:"%TINYXML2%\lib" tinyxml2.lib
if errorlevel 1 exit /b 1

copy /Y "%TINYXML2%\bin\tinyxml2.dll" "%OUTPUT%\tinyxml2.dll" >nul
echo Built %OUTPUT%\ubf_core_self_test.exe
