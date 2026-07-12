# Web 模型设置与浅色界面规格

## 目标

本机单用户可在 Web Harness 中配置 OpenAI-compatible 模型，并在不暴露凭据的
前提下让后续 Planner 与 Verifier 调用新模型。界面采用浅色、现代、简洁的工作台风格。

## 模型设置

- `GET /api/system/model` 只返回脱敏状态。
- `PUT /api/system/model` 接收 Base URL、模型名和可选 API Key，并原子替换运行时客户端。
- `POST /api/system/model/reset` 恢复确定性 Mock 客户端。
- Base URL 只接受不含凭据的 HTTP(S) 地址。
- API Key 只存在于后端进程内存，不写入浏览器存储、数据库或项目文件，也不通过响应回显。
- 所有网页设置随服务重启清除；启动时仍可使用环境变量提供默认模型。

## 界面

- 使用暖白背景、白色卡片、细边框、柔和阴影和靛蓝强调色。
- 模型页面显示当前 Provider、模型和 API Key 是否存在，不显示 Key 内容。
- 表单保存成功后立即清空 API Key 输入框。
- 桌面端使用浅色侧栏，窄屏折叠为图标导航。
- 能力、Skills、Tools 和 MATLAB 脱敏状态仍可在同一页面查看。
