# 本地发布资料构建

这是2026-09-24研究快照的文档构建工具，不会创建Git tag、提交、安装包或上传网站。

在完整HBFidea工作区运行：

```bash
cd /home/kyb/HBFidea/tokensim-hbf
../.venv/bin/python scripts/release/build_release.py
```

生成`docs/release/`中的图表、验证页、HTML展示页、CSV/JSON证据和代码身份清单。构建图表需要matplotlib；当前环境已具备，普通仿真不依赖此文档构建步骤。

- `page_template.html`是展示页模板，内嵌数据从原始汇总生成，不依赖外部脚本或字体服务。
- `README.template.md`是项目根README的发布介绍源稿；它作为本次固定快照的文字维护，修改后同步到根README。
- 指标来自相邻`validation/realhw/sim/diverse_ragged_20260924`及对应复测/前期版本，不重新启动GPU实验。
- 当前构建器对10场景、3749成功匹配做了范围检查。更换campaign时必须同步检查模型、环境、样本、校准方法、README摘要与限制文字，不仅替换数字。
- `code-manifest.sha256`只覆盖清单中声明的运行时、测试、配置与v6测量包，不是全工程归档或许可证明。

本次使用示例的运行证据在`validation/runs/release_docs_20260924`；发布目录包含脱离本机绝对路径的摘要副本。页面与本地链接检查只验证文档本身，不替代模拟器精度验证。

静态预览：

```bash
../.venv/bin/python -m http.server 8793 --bind 127.0.0.1 --directory .
```

访问`http://localhost:8793/docs/release/index.html`。不用服务器时，也可保持release目录结构直接打开index.html；图表和核心交互不需要外网。
