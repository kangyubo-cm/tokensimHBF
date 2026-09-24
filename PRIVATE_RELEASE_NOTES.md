# tokensimHBF — 2026.09.24 私有研究快照

完整模拟器、配置、测试代码、输入数据、真机原始测量、全部已保存的历史模拟与诊断资料。

- full.tar.gz：完整独立交付，约656 MB，解压约2.12 GB。
- .sha256：完整压缩包校验值。
- archive-verification.json：7739个载荷文件与逐文件清单核对通过。
- 主分支提供可浏览代码、说明、主要结果和6495个配套数据/参考工具/原始实验文件的恢复入口；原始完整包是此前冻结快照，Git主分支另增加了私有仓库导航、恢复工具和依赖说明。

已执行277项模拟器测试、26项实验工具测试、8组main对照、4个运行示例及10组CPU重新模拟。主实验均值36/40、全部指标136/160在5%内，并非全部通过。thinking P90修到+0.28%；新traceB复测800/800成功但仍有数值残差。详见仓库CURRENT_ACCEPTANCE和DELIVERY_VERIFICATION。

源码自动生成的ZIP不含Release中的大型输入；使用完整包或restore_artifacts.py获取全部数据。此Release继承私有仓库权限，未开源；保留第三方原许可，不新增开放许可。

## 推荐使用方式与干净环境验证

推荐克隆main，然后执行README中的安装命令及restore_artifacts.py。GitHub维护副本已从仅含Git文件的干净目录恢复全部配套文件，并经过干净Python3.12环境安装和四个运行示例验证，数据恢复工具4项测试通过，6495个配套数据/参考工具/原始实验文件实际恢复与校验成功。

完整tar.gz保留之前的冻结快照和原始校验值。若只下载该包单独运行，在解压目录安装时请使用：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu.lock setuptools==80.10.2
.venv/bin/python lab.py smoke
```

这里显式补齐SimPy 4.0.2所需的pkg_resources依赖；main中的requirements-cpu.lock已包含该项。冻结包无需因GitHub入口和依赖说明的更新而覆盖原始证据。不要把自动生成的Source code压缩包误认成包含全部大型数据的full.tar.gz。
