"""Build the optional exact CPU helper for the current CPython ABI."""
from pathlib import Path
import sysconfig,subprocess,shlex,hashlib,json,platform
root=Path(__file__).resolve().parent;source=root/'TokenSim/hardware/_cpu_kernels.c';target=source.with_name('_cpu_kernels'+sysconfig.get_config_var('EXT_SUFFIX'))
cmd=shlex.split(sysconfig.get_config_var('CC') or 'cc')+['-O3','-shared','-fPIC','-fno-fast-math','-ffp-contract=off','-I'+sysconfig.get_config_var('INCLUDEPY'),str(source),'-o',str(target)]
subprocess.run(cmd,check=True)
metadata={'binary':str(target),'binary_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'python':platform.python_version(),'command':cmd}
target.with_name('cpu_kernel_build.json').write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(metadata))
