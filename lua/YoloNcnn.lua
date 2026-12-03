-- ============================================================
-- YoloNcnn.lua —— 懒人精灵 iOS ncnn YOLO 插件封装（带文件结果备用通道）
--
-- 用法：
--   require('YoloNcnn')      -- 项目里文件名是 yolo插件封装.lua 就 require('yolo插件封装')
--   YoloNcnn.加载(path.."/YoloNcnn.dylib")
--   local h = YoloNcnn.init(param, bin, labels)
--   local boxes = YoloNcnn.detect(h, {x1,y1,x2,y2}, 0.25, 0.45)
--
-- 说明：有些引擎版本 dynlib 的 "string" 返回值会变空，所以这里做了双通道：
--   先按 string 返回取值，取不到就让 dylib 把 JSON 写进 结果文件，再用 readFile 读。
-- ============================================================

YoloNcnn = {
	库 = nil,
	库路径 = nil,
	工作目录 = nil,
	结果文件 = nil,
	截图文件 = "yolo_ncnn_shot.png",
	最后区域 = nil,
}

local function _lib()
	if YoloNcnn.库 == nil then
		print("[YoloNcnn] 库还没加载，先调用 YoloNcnn.加载(路径)")
		return nil
	end
	return YoloNcnn.库
end

local function _读结果()
	if YoloNcnn.结果文件 == nil then
		return nil
	end
	local ok, s = pcall(readFile, YoloNcnn.结果文件)
	if ok and type(s) == "string" then
		return s
	end
	return nil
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

	-- 正常通道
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

	-- 备用通道（结果写文件）
	lib:declare("nx_set_result_path", "void", { "string" })
	lib:declare("nx_info_f", "int", { "int" })
	lib:declare("nx_detect_f", "int", { "int", "string", "float", "float" })
	lib:declare("nx_classify_f", "int", { "int", "string", "int" })
	lib:declare("nx_last_error_f", "int", {})

	YoloNcnn.库 = lib
	YoloNcnn.库路径 = 路径
	YoloNcnn.工作目录 = YoloNcnn.工作目录 or getWorkPath()
	YoloNcnn.结果文件 = YoloNcnn.工作目录 .. "/nx_result.json"
	pcall(function() lib:call("nx_set_result_path", YoloNcnn.结果文件) end)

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

-- info：先试 string，空则走文件
function YoloNcnn.info(h)
	local lib = _lib(); if lib == nil then return nil end
	local s = lib:call("nx_info", h)
	if type(s) == "string" and #s > 0 then
		return s
	end
	lib:call("nx_info_f", h)
	return _读结果()
end

function YoloNcnn.lastError()
	local lib = _lib(); if lib == nil then return nil end
	local s = lib:call("nx_last_error")
	if type(s) == "string" and #s > 0 then
		return s
	end
	lib:call("nx_last_error_f")
	local t = _读结果()
	if t ~= nil then
		local ok, o = pcall(jsonLib.decode, t)
		if ok and type(o) == "table" then
			return o.err or ""
		end
	end
	return ""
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
local function _调检测(lib, h, path, conf, nms)
	local js = lib:call("nx_detect", h, path, conf, nms)
	if type(js) ~= "string" or #js == 0 then
		lib:call("nx_detect_f", h, path, conf, nms)
		js = _读结果()
	end
	return js
end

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

	local js = _调检测(lib, h, path, conf or 0.25, nms or 0.45)
	YoloNcnn.最后区域 = { ox, oy }

	if js == nil or js == "" then
		local err = YoloNcnn.lastError()
		if err ~= nil and err ~= "" then
			print("[YoloNcnn] detect 出错:", err)
		end
		return {}
	end

	local ok, tb = pcall(jsonLib.decode, js)
	if not ok or type(tb) ~= "table" then
		print("[YoloNcnn] 解析 detect 结果失败:", tostring(js))
		return nil
	end
	return tb
end

-- ---------------- 分类 ----------------
local function _调分类(lib, h, path, topk)
	local js = lib:call("nx_classify", h, path, topk)
	if type(js) ~= "string" or #js == 0 then
		lib:call("nx_classify_f", h, path, topk)
		js = _读结果()
	end
	return js
end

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

	local js = _调分类(lib, h, path, topk or 1)
	if js == nil or js == "" then
		local err = YoloNcnn.lastError()
		if err ~= nil and err ~= "" then
			print("[YoloNcnn] classify 出错:", err)
		end
		return {}
	end

	local ok, tb = pcall(jsonLib.decode, js)
	if not ok or type(tb) ~= "table" then
		print("[YoloNcnn] 解析 classify 结果失败:", tostring(js))
		return nil
	end
	return tb
end

-- ---------------- 业务辅助 ----------------
function YoloNcnn.点(box, 偏移x, 偏移y)
	local ox, oy = 0, 0
	if YoloNcnn.最后区域 then
		ox, oy = YoloNcnn.最后区域[1], YoloNcnn.最后区域[2]
	end
	tap(math.ceil(box.x + box.w / 2 + ox + (偏移x or 0)),
		math.ceil(box.y + box.h / 2 + oy + (偏移y or 0)))
end

function YoloNcnn.找(boxes, label)
	for _, b in ipairs(boxes or {}) do
		if b.label == label then return b end
	end
	return nil
end
