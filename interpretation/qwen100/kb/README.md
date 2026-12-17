# 100 件当代艺术作品的离线 RAG

## 库里有什么

- `image_cues.tsv` 按冻结的 100 个作品 ID 保存图像索引。Codex 查看图片后记录三个短标签，如“摄像机和监视器”“陈列柜”“文件序列”。共使用 141 种标签。这是为本作品集编制的检索元数据，新图需要另行编目。索引里的可见线索不直接写入评分提示词。
- `catalog_facts.json` 对八件作品记录简短的制作、信号或展陈事实、来源 URL 和来源快照指纹。例如《四十声部经文歌》将单人录音分配给不同扬声器。《TV Buddha》的目录记录确认信号是实时回送。它们参与检索，评分模型收到通用概念正文。事实取自先前获取的公开机构或研究页面，部分与评委查阅的机构来源相同，应在研究方法中披露。
- `documents.json` 是可直接使用的完整正文。它包含原有 58 篇背景及新增 19 篇方法/媒介条目。新增内容从实际读取的 Tate 术语页整理，含中文改写、原文段落位置与哈希、编制者补充的观察问题及解释边界。涉及录像、声音艺术、档案、场域、交互、人体艺术、动艺、拼贴、蒙太奇、现成品、拼装、单色、抽象、欧普艺术、纪实、肖像、浮雕、雕塑、公共艺术。改写及观察建议需要专家复核。
- `relations.json` 有 38 条具名关系，从媒介连接到概念、相关实践或用于比较的机制。例如“录像 → 比较 → 控制论反馈”“档案 → 相关 → 个人与集体记忆”“声音艺术 → 媒介／展陈 → 装置”。API 支持逆向导航和通过共用主题查找相邻条目。图中另外有图像线索与概念关联，区别于这 38 条专门编写的文档间关系。

## 程序怎样选证据

作品 ID 定位本地图像与编目线索。标题和作者进入 BM25 词项打分；共享视觉线索按其稀有程度加权，匹配已核查的技术事实进一步加权。相关节点有独立线索支持时接收一跳关系加分。最多取三条，返回完整正文、来源、命中词、线索与路径。模型的系统指令及 14 项评分锚点沿用既有实验。调用侧 Python 程序代模型执行检索，不给模型 shell 或联网权限。

在 final_project 目录使用：

```bash
# 从原有正文、可编辑增补和标签表生成新目录，校验图像和图边
.venv/bin/python interpretation/qwen100/kb/build.py
# 以作品 ID 或文字查询本地资料
.venv/bin/python interpretation/qwen100/local_kb.py lookup --work CA-0052
.venv/bin/python interpretation/qwen100/local_kb.py lookup --query "闭路 摄像机"
# 阅读正文，并查看关联条目和可见线索相似的作品
.venv/bin/python interpretation/qwen100/local_kb.py show video
# 离线审计，也可仅生成 100 件作品的 top-3 预览
.venv/bin/python interpretation/qwen100/kb/audit.py
.venv/bin/python interpretation/qwen100/run.py --prepare-only
# 按新图索引重跑本地评分；--retriever legacy 使用旧标题+作者方式
.venv/bin/python interpretation/qwen100/run.py --retriever linked
```

Python 调用：从 local_kb 导入 LocalKnowledge，创建一次实例，再调用 lookup(work_id="CA-0052", limit=3) 或 inspect("video")。单独的文字查询不要求作品 ID，无法找到证据时返回空列表。

## 如何扩充

添加一篇文档时，在 `document_updates.json` 中填正文、来源、相关段落定位、别名和可见线索；在 `relations.json` 中用已有 ID 写关系并给出关系类型。基础 58 篇从上一级 background.json 合入。编辑当前作品的结构化观察更新 `image_cues.tsv`；图像外才能知道的机制写在 `catalog_facts.json`，附来源。运行 build 和 audit，检查排名变化和失效链接。作品级别的解释、评委簿、答案和模型预测不作为建库脚本输入。

## 已验证的范围

相同 100 件作品、同一最多三条的预算，原检索 30 件非空，现索引 100 件非空。开发检查固定取样本顺序第 3 件起每 5 件一张，共 20 件。Codex 对首条结果作 0/1/2 审阅（空或偏题／部分相关／具体适用）。原方法 0 分 17 件、1 分 3 件、2 分 0 件；新版分别为 2、7、11 件。复核依据见 review20.tsv，完整排名见 retrieval_audit.json。这是编制者在已编目的开发语料上自查，不能估计未知作品上的检索准确率，也不能证明评分 MAE 下降。典型剩余错误是把成组的软织物优先匹配到观念艺术、把面具上的绳索优先匹配到贫穷艺术。

3B、7B 均在本地用同一张《TV Buddha》原图及新检索资料完成 14 项合法评分。3B 在该例全为 0。这是接口验证，本次没有重新计算 100 件的模型评分误差。
