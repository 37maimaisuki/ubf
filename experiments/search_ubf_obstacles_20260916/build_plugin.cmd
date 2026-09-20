@echo off
setlocal
set "PROJECT_DIR=D:\UBF\ubf-afsim\"
set "VS_DEV_CMD=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat"
set "AFSIM_ROOT=%PROJECT_DIR%..\afsim-2.9.0-win64\swdev"
set "AFSIM_BUILD=%AFSIM_ROOT%\BUILD"
set "AFSIM_SRC=%AFSIM_ROOT%\src"
set "TINYXML2=%AFSIM_BUILD%\3rd_party\tinyxml2-7.1.0-x64-vs2017"
set "OUTPUT=D:\UBF\experiments\search_ubf_obstacles_20260916\plugin"

if exist "%VS_DEV_CMD%" goto vs_found
echo Visual Studio Build Tools not found
exit /b 1
:vs_found
if exist "%AFSIM_BUILD%\lib\Release\wsf.lib" goto afsim_found
echo AFSIM Release libraries not found
exit /b 1
:afsim_found

call "%VS_DEV_CMD%" -arch=x64 -host_arch=x64 >nul
if errorlevel 1 exit /b 1
if not exist "%OUTPUT%" mkdir "%OUTPUT%"

cl /nologo /std:c++14 /EHsc /W4 /permissive- /O2 /MD /LD ^
  /DWIN32 /D_WINDOWS /DNDEBUG /DPROMOTE_HARDWARE_EXCEPTIONS /D_CRT_SECURE_NO_WARNINGS ^
  /I"%PROJECT_DIR%src" /I"%PROJECT_DIR%plugin" /I"%TINYXML2%\include" ^
  /I"%AFSIM_BUILD%" /I"%AFSIM_BUILD%\include" /I"%AFSIM_BUILD%\wsf\source" /I"%AFSIM_BUILD%\wsf\source\include" ^
  /I"%AFSIM_SRC%\core\wsf\source" /I"%AFSIM_SRC%\core\wsf\source\comm" ^
  /I"%AFSIM_SRC%\core\wsf\source\event_pipe" /I"%AFSIM_SRC%\core\wsf\source\mover" ^
  /I"%AFSIM_SRC%\core\wsf\source\observer" /I"%AFSIM_SRC%\core\wsf\source\processor" ^
  /I"%AFSIM_SRC%\core\wsf\source\sensor" /I"%AFSIM_SRC%\core\wsf_util\source" ^
  /I"%AFSIM_SRC%\tools\util\source" /I"%AFSIM_BUILD%\util\source" ^
  /I"%AFSIM_SRC%\tools\util_script\source" /I"%AFSIM_BUILD%\util_script" /I"%AFSIM_BUILD%\util_script\source" ^
  /I"%AFSIM_SRC%\tools\geodata\source" /I"%AFSIM_BUILD%\geodata\source" ^
  /I"%AFSIM_SRC%\tools\genio\source" /I"%AFSIM_BUILD%\genio" ^
  /I"%AFSIM_SRC%\tools\packetio\source" /I"%AFSIM_BUILD%\packetio" ^
  /I"%AFSIM_SRC%\tools\dis\source" /I"%AFSIM_BUILD%\dis" ^
  /I"%AFSIM_SRC%\tools\tracking_filters\source" /I"%AFSIM_BUILD%\tracking_filters" ^
  /I"%AFSIM_SRC%\tools\profiling\source" /I"%AFSIM_SRC%\tools\profiling\common" /I"%AFSIM_BUILD%\profiling\source" ^
  "D:\UBF\experiments\search_ubf_obstacles_20260916\source\ubf_core.cpp" "D:\UBF\experiments\search_ubf_obstacles_20260916\source\scene_plugin.cpp" ^
  /Fe:"%OUTPUT%\wsf_ubf_scene.dll" ^
  /link /LIBPATH:"%AFSIM_BUILD%\lib\Release" /LIBPATH:"%TINYXML2%\lib" ^
  wsf.lib geodata.lib packetio.lib dis.lib util_script.lib tracking_filters.lib genio.lib ^
  profiling.lib wsf_util.lib util.lib tinyxml2.lib ws2_32.lib
if errorlevel 1 exit /b 1

echo Built %OUTPUT%\wsf_ubf_scene.dll
