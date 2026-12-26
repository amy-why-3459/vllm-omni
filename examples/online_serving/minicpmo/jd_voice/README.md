# 京东语音导购 · MiniCPM-o 5.5

在电脑上打开[本地导购页](http://127.0.0.1:7867/)，用语音打开京东、搜索羽绒服、按编号查看商品详情。推理和网页服务均只监听本机。远程使用时，在 VS Code 的“端口”面板把远端 7867 转发到本机 7867。无需转发模型端口。

## 体验流程

1. 在 Chrome 或 Edge 中点击“开启语音”，在当前页允许使用麦克风。说话时可以查看输入音量条。收到第一条有效指令时才会打开京东。如果浏览器拦截了弹窗，点击“点击继续”打开京东，后续语音指令会复用这个窗口。
2. 说“打开京东”，等导购页显示“我在听，请说”，再说“搜索羽绒服”。每次只说一条，句末停顿约半秒。
3. 看导购页的商品编号，说“打开第二件”或“看看第三件羽绒服的详情”。同一个京东窗口会跳转到对应商品。说“返回列表”可恢复导购页上次的选款顺序。
4. 点击“停止语音”关闭麦克风。没有麦克风也可以点击示例、商品卡片，或在输入框中输入指令。

网页仅能导航到京东首页、搜索页和商品详情页。没有下单、支付或代登录功能。遇到京东登录、访问频率提示或验证时，请先停用麦克风，在京东窗口内手动处理。仅从本机连接可信的模型服务，不要对着麦克风说密码或验证码。

## 商品编号从哪里来

- 默认使用[京东公开榜单一](https://www.jd.com/phb/key_13159fe23d1a9df8f168.html)和[榜单二](https://www.jd.com/phb/key_13150a54fe5ad81dbac1.html)中的六件示例，保存在 `web/products.json`。搜索时仍会访问真实的京东搜索页。示例会按部分款式或品牌词过滤，与京东实时排序可能不同。照片由浏览器直接从京东图片域名加载，库存、价格和在售状态以商品页为准。
- 需要根据当前京东搜索页选款时，点“同步搜索结果”，下载并解压[本地扩展](http://127.0.0.1:7867/jd-voice-bridge.zip)。打开 `chrome://extensions` 或 `edge://extensions`，开启开发者模式，点击“加载已解压的扩展程序”，选择含 `manifest.json` 的目录。也可以直接加载本例的 `extension/`。
- 安装后回到导购页再次搜索。扩展只在匹配的京东搜索页运行，通过浏览器窗口消息返回页面上前六个可识别的商品编号、标题和图片。导购页仅接受来自自己打开的搜索窗口、与当前关键词相符的结果。商品信息不会发给推理服务。页面显示“京东搜索页同步”才代表同步成功。
- 登录跳转、窗口隔离、广告、搜索布局变化或浏览器扩展限制都可能影响读取。若仍显示“京东公开榜单选款”，请按导购页的编号选择。重新搜索会替换列表。演示后可在浏览器中移除扩展。

## 在此工作区启动

进入本分支的仓库根目录，在第一个终端执行以下命令。启动脚本通过 `gpu run` 申请一张卡，在预约进程内恢复分配的设备，并复用相邻示例的 Thinker 配置。模型只输出工具调用，不需要加载语音合成模块。

```bash
source /data/why/scripts/env.sh
export JD_ENV=/data/why/scripts/env.sh
export MODEL_PATH=/data/why/MiniCPM-o-5_5
export MINICPM_DEPS=/data/why/vllm-omni/.tmp/pr12930/deps
export HF_MODULES_CACHE=/data/why/vllm-omni/.tmp/pr12930/hf_modules
bash examples/online_serving/minicpmo/jd_voice/serve_model.sh
```

在第二个终端启动网页服务。模型加载完成后右上角显示“模型就绪”。在其他机器上运行时，按环境调整权重、依赖与激活脚本的路径。如果已安装兼容依赖，可省略 `MINICPM_DEPS` 和 `HF_MODULES_CACHE`。已有 MiniCPM-o 5.5 Duplex 服务时可直接指定其端口，服务模型名需为 `minicpmo-5.5`。

```bash
source /data/why/scripts/env.sh
cd examples/online_serving/minicpmo/jd_voice
python server.py --port 7867 --model-port 18757
```

浏览器端的 AudioWorklet 采集 16 kHz 单声道 PCM16，在本地切分语句。每句最多 8.5 秒，只有检测到语音后才发送到本机代理。代理为每句建立独立的 Realtime 会话。模型在一次 `jd_navigate` 调用中返回听写文本和简短口令，浏览器检查序号是否一致，并用已校验的商品编号构造京东链接。模型有可能听错，尤其是背景噪声、否定句或连续多条指令。请核对导购页显示的选中编号。关闭导购页会释放麦克风，两个服务可分别用 Ctrl+C 停止。

## 离线检查

在本例目录执行以下命令，不需要 GPU 或京东账号。

```bash
source /data/why/scripts/env.sh
node --test checks.mjs
python check_server.py
```
