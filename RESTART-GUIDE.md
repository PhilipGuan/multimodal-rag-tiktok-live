# 重启与排障指引 · TikTok LIVE 知识库 RAG（LangChain 版）

> 面向「重启电脑 / 隔天回到项目」：照着走一遍即可恢复现场。
> 项目根：**本文件所在目录**（下文命令均假定你已 `cd` 到此处）。

---

## 0. 一分钟自检

```bash
source .venv/bin/activate           # 激活本地虚拟环境（Python 3.12）
python -m liverag ingest --check    # ① 只读自检：打印 Key 来源 / 站点 / 模型（不花钱、不建库）
pytest                              # ② 156 项离线单测，零网络、不需要 Key
jupyter lab                         # ③ 打开 rag-lab.ipynb
```

三步全绿 = 环境完好，可以直接干活。

---

## 1. 环境与密钥

| 项 | 位置 | 说明 |
|---|---|---|
| Python 环境 | 本项目目录下 `.venv/` | `python -m venv .venv` + `pip install -r requirements.txt` 即可重建 |
| 密钥 | 本项目目录下 `.env` | 照 [.env.example](.env.example) 填写；`liverag/config.py` 会从项目目录**逐级向上**找 `.env` 并合并（近的覆盖远的），放在上层目录也能读到 |

- `.env` 已被 `.gitignore` 忽略，**永远不要提交**；仓库里只保留占位符模板 `.env.example`。
- 报 `401 invalid_api_key` → Key 与站点不同源（国际站 Key 必须配 `dashscope-intl`）。

---

## 2. 常用命令

```bash
python -m liverag ingest --check                       # 配置自检（只读）
python -m liverag ingest                               # 重建索引（真调 text-embedding-v4，会花额度）
python -m liverag ask "多少粉丝才能开直播？" --mode hybrid   # 提问（中文问 → 英文证据 → 中文答 + [n] 引用）
python -m liverag ask "这张图里的开播门槛是什么？" --image evals/images/tiktok_live_go_live_requirements.png
python -m liverag ask "Diamonds 提现的兑换比例是多少？" --capture   # Type-3 缺口写入台账
python -m liverag serve --port 8000                    # 起 HTTP 服务（POST /retrieve、/answer、GET /healthz）
python -m liverag eval --multimodal                    # 多模态评测（离线 replay；--image-live 才用真 VLM）
python -m liverag eval --limit 10                      # 评测冒烟（不覆盖正式报告）
python -m liverag gaps                                 # 缺口台账：人读表格（--json 机读，--review 复核）
pytest                                                 # 156 项离线单测
```

> `--modes` 用空格分隔（`--modes vector bm25 hybrid`），不是逗号。

---

## 3. 用 notebook 演示

1. 打开 `rag-lab.ipynb`，右上角**选内核** = 本地虚拟环境 `.venv` 的 `Python 3.12`。
2. 直接 **Run All**。索引已建好在 `index_cache/chroma/`，**不用重建**；只有改了 `knowledge/` 语料或切块参数才需要先跑 `python -m liverag ingest`。
3. ⚠️ **改过 `liverag/*.py` 之后必须 `Restart Kernel`** 再跑 notebook。
   否则会撞上 `ImportError: cannot import name 'xxx' from 'liverag.xxx'` —— 那是内核里缓存的**旧模块对象**（`from X import Y` 不会重新读磁盘），代码本身没问题。
   快捷方式：`Cmd+Shift+P` → `Jupyter: Restart Kernel`（或 `Notebook: Restart Kernel and Run All Cells`）。
4. 只想临时重载某个模块：`import importlib, liverag.gaps; importlib.reload(liverag.gaps)`，但彻底干净还是重启内核。
5. 需要联网：生成侧默认 `deepseek`，向量化与视觉侧走 DashScope 国际站。

---

## 4. 保存与关停

**保存**
- Notebook：`Cmd+S`（`.ipynb` 会连同输出一起存盘）。
- 多文件改动：`Cmd+K S`（Save All）。

**关停**
| 对象 | 操作 |
|---|---|
| Notebook 内核 | `Cmd+Shift+P` → `Jupyter: Shutdown Kernel`（**推荐**：释放 Chroma 的 `chroma.sqlite3` 文件锁） |
| `python -m liverag serve` | 终端里 `Ctrl+C` |
| 忘记关的服务 | `pkill -f "liverag serve"`，或 `lsof -nP -iTCP:8000 -sTCP:LISTEN` 查 PID 后 `kill -TERM <pid>` |

---

## 5. 常见坑速查

| 现象 | 原因 / 处理 |
|---|---|
| `ImportError: cannot import name ... from 'liverag.xxx'` | 内核缓存了旧模块 → **Restart Kernel**（不是代码问题） |
| `401 invalid_api_key` | Key 与站点不同源：国际站 Key 配 `dashscope-intl` |
| 中文提问答案跑偏、引用是爬虫文件 | `RAG_EXCLUDE_INDEX_DOCS=1`（默认已开）把 `cg_posts_index.md` / `overview_child_links.md` 剔出检索 |
| 改了语料但答案没变 | 忘了重建索引：`python -m liverag ingest` |
| `pytest` 想联网 | 不需要：测试走 `FakeEmbeddings` / `FakeVision` 假件，0 网络 0 额度 |
| 多模态评测分数很高但怀疑识图 | 默认是 **replay**（回放参考答案，只验证接线）；要评估识图须 `eval --multimodal --image-live` |
