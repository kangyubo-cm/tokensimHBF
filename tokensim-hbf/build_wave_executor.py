"""Build optional whole-wave CPU executor; no approximate arithmetic flags."""
from pathlib import Path
import sysconfig,subprocess,hashlib,json,platform,os
root=Path(__file__).resolve().parent
source=root/'TokenSim/hardware/_wave_executor.cpp'
target=source.with_name('_wave_executor'+sysconfig.get_config_var('EXT_SUFFIX'))
temporary=target.with_name(target.name+'.build-'+str(os.getpid()))
cmd=['g++','-std=c++17','-O3','-shared','-fPIC','-fno-fast-math','-ffp-contract=off','-I'+sysconfig.get_config_var('INCLUDEPY'),str(source),'-o',str(temporary)]
subprocess.run(cmd,check=True)
os.replace(temporary,target)
record={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'python':platform.python_version(),'command':cmd}
target.with_name('wave_executor_build.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
