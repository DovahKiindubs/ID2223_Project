# 艺术作品理解与检索增强

## 当前主数据集 · 当代艺术作品

主数据目录收录从 1,050 件作品中选定的 100 件当代艺术作品。当前 Qwen 3B／7B 配对实验固定使用这 100 件，每件有 14 个维度的 0–4 分单一 AI 评委参考分。两组都直接看图，只输出分数；RAG 组通过本地作品线索和知识图谱检索背景资料。

[作品元数据与预览（Excel）](data/当代艺术作品_100件.xlsx) · [100 件作品清单](data/入选作品.csv) · [冻结参考评分](data/参考评分.csv) · [实验流程和结果](interpretation/qwen100/README.md)

## 使用项目

评分标准、抽样版本和知识卡片分别位于 [参考评分手册](interpretation/reference_100/评分标准.md)、[抽样记录](interpretation/reference_100/版本记录.json) 和 [背景知识库](interpretation/qwen100/kb/README.md)。

在本目录执行以下命令，可用保存的模型回答离线复核最近一次纯评分实验：

```bash
.venv/bin/python interpretation/qwen100/score.py interpretation/qwen100/runs/12fd6ad388b0
```

本地重新推理的环境配置与运行方式见[实验说明](interpretation/qwen100/README.md)。
