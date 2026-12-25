# 切水果 · MiniCPM-o 5.5

这是一个独立的 Realtime 客户端示例，使用原创美术和计分规则。它演示模型如何观察有编号的移动水果，再通过工具调用出刀。模型服务使用本仓库的 MiniCPM-o 5.5 Duplex 实现。

## 运行游戏

在仓库根目录运行以下命令。根据本机环境修改激活脚本和模型权重的绝对路径。启动脚本会先运行本地游戏，再通过 `gpu run` 申请一张 GPU 并以前台方式运行 Thinker。按 Ctrl+C 退出并释放资源。

```bash
export FRUIT_ENV_SCRIPT="/data/$USER/scripts/env.sh"
export MODEL_PATH="/data/$USER/MiniCPM-o-5_5"
source "$FRUIT_ENV_SCRIPT"
bash examples/online_serving/minicpmo/fruit_slice/run.sh
```

打开 [本地游戏](http://127.0.0.1:7865/)。如果在远程机器上运行，请在 IDE 中转发 7865 端口，用浏览器访问本机转发地址。游戏和 WebSocket 共用这个端口。选择「AI 挑战」可查看 GPU 排队和模型加载状态。页面每 4 秒自动检查一次，显示「本地模型已就绪」后点击「连接并开始」。等待期间可以先观看回放。

- **手动模式**。移动鼠标并按住拖动，或用手指滑过水果。数字键 1 到 9 也可出刀。60 秒内每颗水果 10 分，1.35 秒内连击可加分，每颗最高 20 分。切中炸弹扣 30 分，最低为零。
- **实时 AI**。先选西瓜、苹果、橙子、草莓、菠萝或葡萄中的一种。开局后点顶部的目标可以随时更换，分数和倒计时保留。模型根据画面读出编号，游戏只允许切开当前指定的种类。其他水果会自然落下。模型可能漏切。
- **语音指挥**。麦克风默认关闭。打开后可以不预选水果，等你说“只切苹果”再开始计时。也可以中途说“现在只切西瓜”。听取新口令时暂停出刀，识别结果显示在顶部。若听错，直接点顶部改正。
- **实机回放**。不需要模型或麦克风。选择「观看实机回放 · 只切西瓜」，也可以打开 [回放直达链接](http://127.0.0.1:7865/?replay=1)。回放使用固定的一局西瓜挑战，与实时目标选择无关。分数不写入最高分。

仅使用手动模式、回放或已有推理服务时，在安装了 `aiohttp` 的 Python 环境中从仓库根目录运行以下命令即可，无需申请 GPU。

```bash
cd examples/online_serving/minicpmo/fruit_slice
python server.py --port 7865 --model-port 18755
```

## 部署说明

- `server.py` 使用 aiohttp，仅监听 127.0.0.1。它提供静态文件并将同源的 `/v1/realtime` 固定转发给本机推理服务。静态托管页面也可以在「模型连接设置」中选择浏览器可访问的可信 WebSocket 服务。HTTPS 页面连接远程服务时请用 WSS。
- 默认模型别名为 `minicpmo-5.5`。可设置 `MODEL_PATH`、`MODEL_PORT`、`WEB_PORT` 和 `MINICPM_DEPS`。当前机器的 `run.sh` 会在该工作树旁边查找已有的 5.5 依赖。如果在其他机器上运行，需要先准备带有 `minicpmo5_5.MiniCPMO5_5` 的 vLLM、匹配的 vllm-omni，以及包含可信 `fc_protocol.py` 的权重，并适配本机的环境激活和 GPU 预约方式。
- `thinker.yaml` 使用 BF16、TP1、FlashAttention 3 和 Decode / 短 Prefill CUDA Graph，实测设备为一张 NVIDIA L20X。模型加载约占 66 GiB，还需要 KV 缓存及运行空间。这里只用视觉、语音输入和文本工具调用，未启动 Talker 或 Code2Wav。
- 页面不会采集摄像头或桌面。出刀时每秒发送一帧游戏画布 JPEG 和 16 kHz 单声道 PCM16。未授权麦克风时发送静音，暂停时停发，退出后关闭媒体轨道。手动和回放模式不建立推理连接。
- MiniCPM-o 5.5 在创建会话时固定指令和工具。语音识别会话只接收音频，只能调用 `set_target(fruit)`。视觉会话只声明 `slice_fruit(id)`。换目标时关闭原会话，按新目标建立会话，保留对局状态。每颗水果使用本局唯一的随机编号。客户端按 `call_id` 去重，出刀前校验编号、可见性和当前目标。选错种类时返回 `wrong_target`，保留水果和原有分数。参见[仓库协议](../../../../docs/serving/realtime_duplex_api.md#minicpm-o-55)。
- `web/recording.mjs` 来自分支 `7eae639e74` 的一局 60 秒无麦克风实测，记录了水果的出生时间、初始轨迹、工具调用时刻及命中与否。该局收到 13 次调用，切中 12 颗西瓜，得分 120。文件不包含媒体流、凭证或会话标识。

## 检查

```bash
cd examples/online_serving/minicpmo/fruit_slice
node --test test.mjs
ruff check server.py
```

美术资源与生成提示词见 [ART.md](ART.md)。
