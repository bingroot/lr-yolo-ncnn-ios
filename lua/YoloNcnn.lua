-- ============================================================
-- YoloNcnn.lua —— 懒人精灵 iOS ncnn YOLO 插件封装
--
-- 用法（和安卓 don.yolo 插件基本一致）：
--   local outdir = getWorkPath()
--   -- 插件和模型可以先 downloadFile/unZip，或 extractAssets 释放
--   YoloNcnn.加载(outdir .. "/YoloNcnn.dylib")
--
--   local h = YoloNcnn.init(outdir.."/tx_weizhi.param", outdir.."/tx_weizhi.bin", "")
--   local boxes = YoloNcnn.detect(h, {100, 200, 800, 900}, 0.25, 0.45)
--   for i, b in ipairs(boxes) do print(b.cls, b.label, b.score, b.x, b.y, b.w, b.h) end
--
--   local cls = YoloNcnn.initEx(outdir.."/tx_class.param", outdir.."/tx_class.bin", outdir.."/tx_class.txt", 64, 6)
--   YoloNcnn.setNorm(cls, 1)
--   YoloNcnn.setClsCrop(cls, 0)
--   local top = YoloNcnn.classify(cls, {x, y, x + w, y + h}, 5)
-- ============================================================

YoloNcnn = {
	库 = nil,
	库路径 = nil,
	工作目录 = nil,
	截图文件 = "yolo_ncnn_shot.png",
	最后区域 = nil,   -- {x, y}，用于 点() 换算绝对坐标
}

local function _lib()
	if YoloNcnn.库 == nil then
		print("[YoloNcnn] 库还没加载，先调用 YoloNcnn.加载(路径)")
		return nil
	end
	return YoloNcnn.库
end

-- 加载 dylib 并声明所有函数
function YoloNcnn.加载(路径)
	if 路径 == nil then
		print("[YoloNcnn] 路径为空")
		return nil
	end
	local lib = dynlib.open(路径)
	if lib == nil then
		print("[YoloNcnn] dynlib.open 失败:", 路径)
		return nil
	end

	lib:declare("nx_init", "int", { "string", "string", "string" })
	lib:declare("nx_init_ex", "int", { "string", "string", "string", "int", "int" })
	lib:declare("nx_set_norm", "void", { "int", "int" })
	lib:declare("nx_set_norm_value", "void", { "int", "float", "float", "float", "float", "float", "float" })
	lib:declare("nx_set_cls_crop", "void", { "int", "int" })
	lib:declare("nx_set_input_size", "void", { "int", "int" })
	lib:declare("nx_set_has_obj", "void", { "int", "int" })
	lib:declare("nx_detect", "string", { "int", "string", "float", "float" })
	lib:declare("nx_classify", "string", { "int", "string", "int" })
	lib:declare("nx_info", "string", { "int" })
	lib:declare("nx_last_error", "string", {})
	lib:declare("nx_release", "void", { "int" })
	lib:declare("nx_release_all", "void", {})

	YoloNcnn.库 = lib
	YoloNcnn.库路径 = 路径
	YoloNcnn.工作目录 = YoloNcnn.工作目录 or getWorkPath()
	print("[YoloNcnn] 加载成功:", 路径)
	return lib
end

-- ---------------- 模型 ----------------
function YoloNcnn.init(param, bin, labels)
	local lib = _lib()
	if lib == nil then return nil end
	local h = lib:call("nx_init", param, bin or "", labels or "")
	if h == nil or h == 0 then
		print("[YoloNcnn] init 失败:", lib:call("nx_last_error"))
		return nil
	end
	return h
end

function YoloNcnn.initEx(param, bin, labels, size, threads)
	local lib = _lib()
	if lib == nil then return nil end
	local h = lib:call("nx_init_ex", param, bin or "", labels or "", size or 64, threads or 4)
	if h == nil or h == 0 then
		print("[YoloNcnn] initEx 失败:", lib:call("nx_last_error"))
		return nil
	end
	return h
end

function YoloNcnn.setNorm(h, mode)
	local lib = _lib(); if lib then lib:call("nx_set_norm", h, mode or 0) end
end

-- 校准用：直接给 mean / norm（0~255 尺度）
function YoloNcnn.setNormValue(h, mr, mg, mb, nr, ng, nb)
	local lib = _lib(); if lib then lib:call("nx_set_norm_value", h, mr, mg, mb, nr, ng, nb) end
end

function YoloNcnn.setClsCrop(h, mode)
	local lib = _lib(); if lib then lib:call("nx_set_cls_crop", h, mode or 0) end
end

function YoloNcnn.setInputSize(h, size)
	local lib = _lib(); if lib then lib:call("nx_set_input_size", h, size or 640) end
end

function YoloNcnn.setHasObj(h, has)
	local lib = _lib(); if lib then lib:call("nx_set_has_obj", h, has and 1 or 0) end
end

function YoloNcnn.info(h)
	local lib = _lib(); if lib == nil then return nil end
	return lib:call("nx_info", h)
end

function YoloNcnn.lastError()
	local lib = _lib(); if lib == nil then return nil end
	return lib:call("nx_last_error")
end

function YoloNcnn.release(h)
	local lib = _lib(); if lib then lib:call("nx_release", h) end
end

function YoloNcnn.releaseAll()
	local lib = _lib(); if lib then lib:call("nx_release_all") end
end

-- ---------------- 截图辅助 ----------------
local function _截图(区域)
	local img = QImage.new()
	if img == nil then
		print("[YoloNcnn] QImage.new 失败")
		return nil
	end
	local ok
	if 区域 ~= nil then
		ok = img:snapShot(区域[1], 区域[2], 区域[3], 区域[4])
	else
		ok = img:snapShot()
	end
	if not ok then
		print("[YoloNcnn] 截图失败")
		return nil
	end
	local dir = YoloNcnn.工作目录 or getWorkPath()
	local path = dir .. "/" .. YoloNcnn.截图文件
	if not img:save(path) then
		print("[YoloNcnn] 保存截图失败:", path)
		return nil
	end
	return path
end

-- ---------------- 检测 ----------------
-- 区域：{x1,y1,x2,y2} 截这块；字符串 直接当图片路径；nil 全屏
function YoloNcnn.detect(h, 区域, conf, nms)
	local lib = _lib()
	if lib == nil then return nil end

	local path, ox, oy = nil, 0, 0
	if type(区域) == "string" then
		path = 区域
	elseif type(区域) == "table" then
		ox, oy = 区域[1], 区域[2]
		path = _截图(区域)
	else
		path = _截图(nil)
	end
	if path == nil then return nil end

	local js = lib:call("nx_detect", h, path, conf or 0.25, nms or 0.45)
	if js == nil or js == "" or js == "[]" then
		local err = lib:call("nx_last_error")
		if err ~= nil and err ~= "" then
			print("[YoloNcnn] detect 出错:", err)
		end
		YoloNcnn.最后区域 = { ox, oy }
		return {}
	end

	YoloNcnn.最后区域 = { ox, oy }
	local ok, tb = pcall(jsonLib.decode, js)
	if not ok or type(tb) ~= "table" then
		print("[YoloNcnn] 解析 detect 结果失败:", js)
		return nil
	end
	return tb
end

-- ---------------- 分类 ----------------
-- 目标：{x1,y1,x2,y2} 或 图片路径
function YoloNcnn.classify(h, 目标, topk)
	local lib = _lib()
	if lib == nil then return nil end

	local path
	if type(目标) == "string" then
		path = 目标
	elseif type(目标) == "table" then
		path = _截图(目标)
	else
		print("[YoloNcnn] classify 需要区域或路径")
		return nil
	end
	if path == nil then return nil end

	local js = lib:call("nx_classify", h, path, topk or 1)
	if js == nil or js == "" or js == "[]" then
		local err = lib:call("nx_last_error")
		if err ~= nil and err ~= "" then
			print("[YoloNcnn] classify 出错:", err)
		end
		return {}
	end

	local ok, tb = pcall(jsonLib.decode, js)
	if not ok or type(tb) ~= "table" then
		print("[YoloNcnn] 解析 classify 结果失败:", js)
		return nil
	end
	return tb
end

-- ---------------- 业务辅助 ----------------
-- 点一个框的中心（自动加回截图区域原点）
function YoloNcnn.点(box, 偏移x, 偏移y)
	local ox, oy = 0, 0
	if YoloNcnn.最后区域 then
		ox, oy = YoloNcnn.最后区域[1], YoloNcnn.最后区域[2]
	end
	tap(math.ceil(box.x + box.w / 2 + ox + (偏移x or 0)),
		math.ceil(box.y + box.h / 2 + oy + (偏移y or 0)))
end

-- 按 label 找第一个框
function YoloNcnn.找(boxes, label)
	for _, b in ipairs(boxes or {}) do
		if b.label == label then return b end
	end
	return nil
end
