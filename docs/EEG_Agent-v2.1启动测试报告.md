# EEG_Agent v2.1 启动测试报告

## 1. 启动结论

EEG_Agent 前后端已成功启动并保持运行，默认浏览器已经打开数据上传页面：

- 浏览器入口：<http://127.0.0.1:5173/upload>
- 前端首页：<http://127.0.0.1:5173/>
- 后端 API：<http://127.0.0.1:8010>
- 后端健康检查：<http://127.0.0.1:8010/health>

当前可以进入界面、选择实验范式并开始上传 EEG 数据。完整 MATLAB/EEGLAB 处理环境尚未配置，因此涉及连续预处理、ICA、Epoch、ERP/TFR 的真实 MATLAB 执行暂不可完成；这不影响网页、上传入口、Run Workspace 和 Human-in-the-loop 界面测试。

## 2. 环境信息

| 项目 | 检查结果 |
|---|---|
| Git 分支 | `main` |
| 当前基线 commit | `122bc3d` |
| Git 工作区 | 存在此前 v2.1 未提交修改；本次未覆盖或清理 |
| 系统默认 Python | 3.13.6，不符合项目 `<3.13` 要求，未用于启动 |
| 项目 `.venv` Python | 3.12.13，符合 `>=3.12,<3.13` |
| Node.js | v22.20.0 |
| npm | 10.9.3 |
| `uv` | 0.11.28 |
| Backend dependencies | 已安装，FastAPI/Uvicorn/项目模块导入成功 |
| Frontend dependencies | `frontend/node_modules` 已存在 |
| 必需目录 | `src/`、`frontend/`、`config/`、`tests/` 均存在 |

项目根目录没有 `.env`。本次使用源码内安全默认值启动：localhost 单机监听、Mock 模型、`.data` 数据目录。没有创建包含占位 MATLAB 路径的 `.env`，也没有写入任何密钥。

## 3. 后端启动方式

源码确认的入口：

```powershell
.\.venv\Scripts\eeg-agent.exe serve
```

等价的 README/uv 方式：

```powershell
uv run eeg-agent serve
```

实际配置：

- FastAPI 应用：`eeg_agent.api.app:app`
- Uvicorn：单 worker
- 监听：`127.0.0.1:8010`
- 数据目录：`D:\homework project\EEG_Agent-v2.0\.data`
- SQLite：`.data\eeg_agent.db`
- Run 工作区：`.data\runs`
- Paradigm 配置：`config\paradigms`
- CORS：允许 `localhost:5173` 和 `127.0.0.1:5173`

数据库不需要单独执行初始化命令。FastAPI lifespan 会创建 `.data`、执行 Repository schema 初始化/迁移、恢复中断状态并初始化模型配置。

健康检查实际结果：

```json
{
  "status": "ok",
  "database_schema": 4,
  "model_provider": "mock",
  "model_configured": true
}
```

当前后端监听进程 PID 为 `4592`，日志位于：

- `.data\logs\backend.stdout.log`
- `.data\logs\backend.stderr.log`

## 4. 前端启动方式

`frontend/package.json` 定义的开发命令：

```powershell
npm run dev -- --host 127.0.0.1
```

Vite 配置：

- 前端端口：`5173`
- `/api` 请求代理到：`http://127.0.0.1:8010`
- 无需额外设置 API URL 环境变量

当前 Vite 监听进程 PID 为 `37280`，日志位于：

- `.data\logs\frontend.stdout.log`
- `.data\logs\frontend.stderr.log`

## 5. 最小功能验证

未上传数据，也未执行完整 EEG 分析。

| 验证项 | 结果 |
|---|---|
| `/` 首页入口 | HTTP 200 |
| `/overview` 首页 | HTTP 200 |
| `/upload` 上传页 | HTTP 200 |
| `/runs/new` Run 创建入口 | HTTP 200，前端路由到上传流程 |
| `/runs/:runId` Workspace 路由 | SPA 入口 HTTP 200 |
| 前端 → `/api/paradigms` → 后端 | 通信成功 |
| `p300-oddball` | 可从 API 读取并选择 |
| `sub03-ui` | 可从 API 读取并选择 |
| Review / Question / Permission / Workspace 组件测试 | 通过 |
| 前端 Vitest | 7 files、12 tests 全部通过 |

说明：Workspace 的空路由可加载前端，但实际查看某个 Workspace 仍需要创建真实 Run ID；本轮没有为界面冒烟测试制造或上传伪 EEG 数据。

## 6. 遇到的问题与处理

1. 系统 `python` 为 3.13.6，而项目要求 Python 3.12。处理方式是使用项目已有 `.venv` 的 Python 3.12.13，不修改依赖版本。
2. 本机 npm 不在常见的 `C:\Program Files\nodejs`，实际位于 `D:\APP download\node.js\npm.cmd`。读取 `Get-Command npm` 后按真实路径启动。
3. 健康端点不是示例中的 `/api/health`，源码实际定义为 `/health`。改用真实路由后返回 200。
4. 前端组件测试本次耗时约 48 秒，但最终全部通过；运行中的前后端服务没有受到影响。

本次没有修改业务逻辑代码，没有安装新依赖，也没有变更 CORS、API 地址或数据库 schema。

## 7. MATLAB/EEGLAB 状态

`eeg-agent doctor --json` 的结果显示：

- 项目 MATLAB 脚本入口存在；
- MATLAB executable 未配置；
- EEGLAB root 未配置；
- Clean Rawdata 未配置；
- MATLAB preprocessing runtime 不可用。

因此当前可以继续：界面浏览、范式选择、Run 创建、上传入口、权限/审核交互和非 MATLAB 能力测试。

当前不能宣称完成：真实 MATLAB 连续预处理、ICA、Epoch、ERP/TFR 科学计算。要运行这些步骤，需要以后显式配置：

```dotenv
EEG_AGENT_MATLAB_EXECUTABLE=本机matlab.exe绝对路径
EEG_AGENT_EEGLAB_ROOT=本机EEGLAB目录
EEG_AGENT_CLEAN_RAWDATA_ROOT=clean_rawdata插件目录
```

## 8. 当前可执行的用户步骤

1. 在已经打开的 <http://127.0.0.1:5173/upload> 选择 `p300-oddball` 或 `sub03-ui`。
2. 选择对应的 EEG 文件；BrainVision 数据应同时选择 `.vhdr`、`.vmrk`、`.eeg`，外置 EEGLAB 数据应同时选择 `.set` 和 `.fdt`。
3. 检查自动生成的分析意图后创建 Run。
4. 在 Run Workspace 查看 Agent 状态、Question、科学 Review 和系统 Permission。

服务当前保持运行。关闭服务时可结束 PID `4592`（后端）和 PID `37280`（前端）。

