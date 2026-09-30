"""Compile unchanged Python memory semantics; no inferred/native numeric types."""
from pathlib import Path
import hashlib,json,sys,subprocess
sys.path.insert(0,"/home/kyb/HBFidea/tools/cython_3_1_8")
from setuptools import setup,Extension
from Cython.Build import cythonize
root=Path(__file__).resolve().parent
names=["memory_fabric","campaign_memory","hybrid_moe_memory","dense_attention_memory","sparse_moe_memory","ced_engram_memory"]
extensions=[Extension("TokenSim.hardware."+name,
 [str(root/"tokensim-hbf/TokenSim/hardware"/(name+".py"))],
 extra_compile_args=["-O3","-fno-fast-math","-ffp-contract=off","-fno-strict-aliasing"]) for name in names]
setup(name="tokensimhbf-exact-host-memory",ext_modules=cythonize(extensions,nthreads=0,
 compiler_directives={"language_level":3,"annotation_typing":False,
 "infer_types":False,"binding":True,"boundscheck":True,"nonecheck":True},
 build_dir=str(root/"cython_build")),script_args=["build_ext","--inplace","-j","1"])
