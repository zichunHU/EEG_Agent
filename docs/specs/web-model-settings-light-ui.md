# Web 模型设置与浅色界面规格

## 目标

本机单用户可在 Web Harness 中配置 OpenAI-compatible 模型，并在不暴露凭据的
前提下让后续 Planner 与 Verifier 调用新模型。界面采用浅色、现代、简洁的工作台风格。

## 模型设置

- `/api/model-profiles` 提供多配置 CRUD，`/active` 在 OpenAI-compatible 配置与 Mock
  之间原子切换，`/test` 与 `/models` 分别执行真实最小请求和模型发现。
- Base URL 只接受不含凭据的 HTTP(S) 地址。
- API Key 不写入浏览器存储、不通过响应回显，以权限 `0600` 保存在
  `.data/model-profiles.json`。
- 网页配置跨重启保留；旧环境变量仅在配置文件不存在时执行一次导入。

## 界面

- 使用暖白背景、白色卡片、细边框、柔和阴影和靛蓝强调色。
- 模型页面显示配置列表、当前 Provider、模型和 API Key 是否存在，不显示 Key 内容。
- 表单保存成功后立即清空 API Key 输入框。
- 桌面端使用浅色侧栏，窄屏折叠为图标导航。
- 能力、Skills、Tools 和 MATLAB 脱敏状态仍可在同一页面查看。
