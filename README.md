# lr-yolo-ncnn-ios

懒人精灵 iOS 版可用的 ncnn YOLO 插件（dylib），对标安卓 `don.yolo` 插件：

- 检测：`init(param, bin, labels)` + `detect(handle, 截图区域, conf, nms)`
- 分类：`initEx(param, bin, labels, size, threads)` + `classify(handle, 区域, topk)`
- 模型：YOLOv5 / v8 / v11 / v26 导出的 **ncnn param + bin**（不做 ONNX）

## 目录

```
src/plugin.mm              插件实现（C ABI + UIKit 解码 + ncnn 推理）
lua/YoloNcnn.lua           Lua 封装（dynlib declare/call、截图、坐标辅助）
lua/测试.lua               示例调用
.github/workflows/build.yml GitHub Actions：macOS runner 编译 dylib 并签名
.github/ncnn-version.txt   ncnn 构建缓存 key
```

## 构建

> 首次构建需要从源码编译 ncnn（约 15–25 分钟），之后命中缓存只需 1–2 分钟。
>
> 如果 Actions 里的 job 显示 “cancelled” 且 1 秒就结束、没有任何 step，说明 runner 没分配上，
> 跑一次 `probe-runners` 工作流即可判断是账号/runner 问题还是构建问题。

push 到 `main` 后，Actions 会自动：

1. 在 `macos-14` runner 上编译 ncnn（iPhoneOS arm64，静态库，缓存复用）
2. 编译 `YoloNcnn.dylib`
3. `ldid -S`（或 ad-hoc codesign）签名
4. 上传 artifact；打 tag（`v*`）时自动挂到 Release

构建产物：Actions 运行页面底部的 `YoloNcnn-dylib` artifact，解压得到 `YoloNcnn.dylib`。

## 机型/加载

- arm64（iOS 13+），TrollStore / 越狱环境用 `dynlib.open()` 加载
- 模型和 labels 放 `getWorkPath()` 下，用 `downloadFile` + `unZip` 或 `extractAssets` 释放

## 用法（Lua）

```lua
local outdir = getWorkPath()
YoloNcnn.加载(outdir .. "/YoloNcnn.dylib")

-- 检测
local h = YoloNcnn.init(outdir.."/tx_weizhi.param", outdir.."/tx_weizhi.bin", "")
local boxes = YoloNcnn.detect(h, {100, 200, 800, 900}, 0.25, 0.45)
for i, b in ipairs(boxes) do
    print(i, b.cls, b.label, b.score, b.x, b.y, b.w, b.h)
end

-- 分类
local cls = YoloNcnn.initEx(outdir.."/tx_class.param", outdir.."/tx_class.bin", outdir.."/tx_class.txt", 64, 6)
YoloNcnn.setNorm(cls, 1)
YoloNcnn.setClsCrop(cls, 0)
local top = YoloNcnn.classify(cls, {boxes[1].x, boxes[1].y, boxes[1].x + boxes[1].w, boxes[1].y + boxes[1].h}, 5)
```

## 接口

| 函数 | 说明 |
|---|---|
| `nx_init(param, bin, labels)` | 检测模型，默认输入 640 |
| `nx_init_ex(param, bin, labels, size, threads)` | 检测/分类通用；`size>0` 时按分类模型处理 |
| `nx_set_norm(h, 0/1)` | 0 = 0~1（检测），1 = [-1,1]（分类默认） |
| `nx_set_norm_value(h, mr,mg,mb, nr,ng,nb)` | 校准用，直接指定 mean/norm |
| `nx_set_cls_crop(h, 0/1)` | 0 拉伸，1 居中裁正方形 |
| `nx_set_input_size(h, size)` | 改检测输入尺寸 |
| `nx_set_has_obj(h, 0/1)` | 输出是否带 objectness（v5 类） |
| `nx_detect(h, pngPath, conf, nms)` | 返回 JSON 数组 |
| `nx_classify(h, pngPath, topk)` | 返回 JSON 数组 |
| `nx_info / nx_last_error / nx_release / nx_release_all` | 常规 |

检测结果字段：`x y w h score cls label`（坐标是截图图片的像素坐标）。

## 模型侧说明

- 检测模型要求 `out0` 形状 `(8400, 4+nc)` 且 box 已在图内解码、分类分数已 sigmoid（你给的 param 都满足）
- 分类模型 `out0` 是 logits，插件内做 softmax + topk
- labels 文件一行一个类别，行号即 class 下标（空行也会占位）
