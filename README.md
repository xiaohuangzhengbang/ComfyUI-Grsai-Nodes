# Grsai Nodes for ComfyUI

把图像任务的提交和下载分开。等待时间不够时，可以用原任务 ID 继续取图。也可以直接生成单图，或让模型读取参考图并回答问题。

Submit image jobs, retrieve results by task ID, or use text and vision chat in ComfyUI.

[打开示例工作流](examples/grsai-image.json) · [安装与导入](#安装与导入)

![Grsai 提交图像任务连接下载图像结果，再把图片送到预览图像](docs/images/grsai-image.png)

*ComfyUI 实机截图。示例只展示节点配置和连线，密钥留空，未请求云端生成。*

## 案例 · 雨伞商品静物

> 一把鹅黄色折叠伞立在浅灰色台座上，伞面留有水珠。柔和侧光，干净的产品静物摄影，无文字。

1. 在「Grsai 提交图像任务」和「Grsai 下载图像结果」填写同一个密钥。示例使用 `nano-banana-fast`、`1K` 和自动宽高比。
2. 运行一次。提交节点把「任务ID」传给下载节点，后者每 3 秒查询一次，最多等待 120 秒。拿到图片后会在「预览图像」显示。需要保留文件时，可将「图片」接到「保存图像」。
3. 如果只有空白图，**先断开提交节点的任务 ID 连线**，在下载节点手动填写原 ID。把下载节点的「执行信息」接到「预览任意」，再运行查看状态。保留提交连线重新运行可能生成另一笔付费任务。

## 安装与导入

在 `ComfyUI/custom_nodes` 目录执行下面的命令，然后完全退出并重启 ComfyUI。

```bash
git clone https://github.com/xiaohuangzhengbang/ComfyUI-Grsai-Nodes.git
```

打开 [grsai-image.json](examples/grsai-image.json)，点击 GitHub 的 **Download raw file**，把下载的 JSON 拖到画布上。查看示例无需密钥。实际运行需要 Grsai API Key，可能产生费用。分享工作流或输出文件前请清除密钥及相关元数据。

## 选哪个节点

| 需求 | 使用方式 |
| --- | --- |
| 偶尔试一张图 | `Grsai 单张图像生成` 一次完成提交和等待 |
| 多条提示词分批出图 | `Grsai 提交图像任务` 配合 `Grsai 下载图像结果`，按 ID 取回 |
| 拟写商品文案 | `Grsai 文本对话`，输入商品规格与字数要求 |
| 看图提取卖点 | `Grsai 图文对话`，接入图片，要求只描述可见特征 |

任务保存在本机插件目录的 `grsai_image_tasks.json`。下载时可从这里找到原 ID。节点优先使用国内接口，必要时切换到全球接口，请只上传允许发送给服务商的素材。
