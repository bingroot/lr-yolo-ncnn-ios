-- ============================================================
-- 测试.lua —— 在懒人精灵 iOS 里跑通插件的示例
-- 依赖：YoloNcnn.lua、YoloNcnn.dylib、模型文件都已放到 getWorkPath() 下
-- ============================================================

-- 1) 加载 dylib
local outdir = getWorkPath()
YoloNcnn.加载(outdir .. "/YoloNcnn.dylib")

-- 2) 检测模型（点选的范围模型）
local h = YoloNcnn.init(outdir .. "/tx_weizhi.param", outdir .. "/tx_weizhi.bin", "")
if h == nil then
	print("检测模型加载失败")
	exitScript()
end
print("检测模型 info:", YoloNcnn.info(h))

-- 3) 截一块区域跑检测
local 区域 = { 26, 345, 1048, 1179 }
local boxes = YoloNcnn.detect(h, 区域, 0.25, 0.45)
print("检测到", #boxes, "个框")
for i, b in ipairs(boxes) do
	print(string.format("  #%d cls=%d conf=%.3f x=%d y=%d w=%d h=%d",
		i, b.cls, b.score, b.x, b.y, b.w, b.h))
end

-- 4) 分类模型（点选的识别模型）
local cls = YoloNcnn.initEx(outdir .. "/tx_class.param", outdir .. "/tx_class.bin",
	outdir .. "/tx_class.txt", 64, 6)
if cls == nil then
	print("分类模型加载失败")
	exitScript()
end
YoloNcnn.setNorm(cls, 1)
YoloNcnn.setClsCrop(cls, 0)
print("分类模型 info:", YoloNcnn.info(cls))

-- 对第一个框做分类
if #boxes > 0 then
	local b = boxes[1]
	local 小区域 = { 区域[1] + b.x, 区域[2] + b.y, 区域[1] + b.x + b.w, 区域[2] + b.y + b.h }
	local top = YoloNcnn.classify(cls, 小区域, 5)
	for i, t in ipairs(top or {}) do
		print(string.format("  分类 #%d cls=%d %s %.4f", i, t.cls, tostring(t.label), t.score))
	end
end

-- 5) 释放
YoloNcnn.releaseAll()
print("测试结束")
