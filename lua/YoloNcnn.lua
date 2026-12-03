-- ============================================================
-- YoloNcnn.lua —— 懒人精灵 iOS ncnn YOLO 插件封装
--
-- 兼容新旧 dylib：
--   新 dylib 有 nx_*_f 这组“结果写文件”的备用函数；
--   旧 dylib 没有这些符号，declare 会报错，所以这里每个 declare 都用 pcall，
--   缺哪个就跳过对应功能，不会让整个脚本停掉。
-- ============================================================

YoloNcnn = {
	库 = nil,
	库路径 = nil,
	工作目录 = nil,
	结果文件 = nil,
	截图文件 = "yolo_ncnn_shot.png",
	最后区域 = nil,
	可用 = {},
	缩放 = 1,         -- 屏幕 scale（截图是像素坐标，tap 是逻辑坐标）
}

local function _lib()
	if YoloNcnn.库 == nil then
		print("[YoloNcnn] 库还没加载，先调用 YoloNcnn.加载(路径)")
		return nil
	end
	return YoloNcnn.库
end

local function _declare(lib, name, ret, args)
	local ok = pcall(function()
		lib:declare(name, ret, args)
	end)
	YoloNcnn.可用[name] = ok
	return ok
end

local function _读结果()
	if YoloNcnn.结果文件 == nil then
		return nil
	end
	local ok, s = pcall(readFile, YoloNcnn.结果文件)
	if ok and type(s) == "string" and #s > 0 then
		return s
	end
	return nil
end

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

	-- 基础接口
	_declare(lib, "nx_init", "int", { "string", "string", "string" })
	_declare(lib, "nx_init_ex", "int", { "string", "string", "string", "int", "int" })
	_declare(lib, "nx_set_norm", "void", { "int", "int" })
	_declare(lib, "nx_set_norm_value", "void", { "int", "float", "float", "float", "float", "float", "float" })
	_declare(lib, "nx_set_cls_crop", "void", { "int", "int" })
	_declare(lib, "nx_set_input_size", "void", { "int", "int" })
	_declare(lib, "nx_set_has_obj", "void", { "int", "int" })
	_declare(lib, "nx_detect", "string", { "int", "string", "float", "float" })
	_declare(lib, "nx_classify", "string", { "int", "string", "int" })
	_declare(lib, "nx_info", "string", { "int" })
	_declare(lib, "nx_last_error", "string", {})
	_declare(lib, "nx_release", "void", { "int" })
	_declare(lib, "nx_release_all", "void", {})

	-- 备用文件通道（新 dylib 才有）
	_declare(lib, "nx_set_result_path", "void", { "string" })
	_declare(lib, "nx_info_f", "int", { "int" })
	_declare(lib, "nx_detect_f", "int", { "int", "string", "float", "float" })
	_declare(lib, "nx_classify_f", "int", { "int", "string", "int" })
	_declare(lib, "nx_last_error_f", "int", {})

	YoloNcnn.库 = lib
	YoloNcnn.库路径 = 路径
	YoloNcnn.工作目录 = YoloNcnn.工作目录 or getWorkPath()
	YoloNcnn.结果文件 = YoloNcnn.工作目录 .. "/nx_result.json"
	pcall(function()
		local si = getScreenInfo()
		if si ~= nil and si.scale ~= nil and tonumber(si.scale) ~= nil then
			YoloNcnn.缩放 = tonumber(si.scale)
		end
	end)
	if YoloNcnn.可用["nx_set_result_path"] then
		pcall(function() lib:call("nx_set_result_path", YoloNcnn.结果文件) end)
	end

	print(string.format("[YoloNcnn] 加载成功: %s  备用通道=%s",
		路径, tostring(YoloNcnn.可用["nx_set_result_path"] == true)))
	return lib
end

-- ---------------- 模型 ----------------
function YoloNcnn.init(param, bin, labels)
	local lib = _lib()
	if lib == nil then return nil end
	local h = lib:call("nx_init", param, bin or "", labels or "")
	if h == nil or h == 0 then
		pcall(function() print("[YoloNcnn] init 失败:", lib:call("nx_last_error")) end)
		return nil
	end
	return h
end

function YoloNcnn.initEx(param, bin, labels, size, threads)
	local lib = _lib()
	if lib == nil then return nil end
	local h = lib:call("nx_init_ex", param, bin or "", labels or "", size or 64, threads or 4)
	if h == nil or h == 0 then
		pcall(function() print("[YoloNcnn] initEx 失败:", lib:call("nx_last_error")) end)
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

function YoloNcnn.info(h)
	local lib = _lib(); if lib == nil then return nil end
	if YoloNcnn.可用["nx_info_f"] then
		lib:call("nx_info_f", h)
		return _读结果()
	end
	return lib:call("nx_info", h)
end

function YoloNcnn.lastError()
	local lib = _lib(); if lib == nil then return nil end
	if YoloNcnn.可用["nx_last_error_f"] then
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
local function _调检测(lib, h, path, conf, nms)
	if YoloNcnn.可用["nx_detect_f"] then
		lib:call("nx_detect_f", h, path, conf, nms)
		return _读结果()
	end
	return lib:call("nx_detect", h, path, conf, nms)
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
	if YoloNcnn.可用["nx_classify_f"] then
		lib:call("nx_classify_f", h, path, topk)
		return _读结果()
	end
	return lib:call("nx_classify", h, path, topk)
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
	local s = YoloNcnn.缩放 or 1
	tap(math.ceil((box.x + box.w / 2 + ox + (偏移x or 0)) / s),
		math.ceil((box.y + box.h / 2 + oy + (偏移y or 0)) / s))
end

-- 像素坐标直接点击（换算成逻辑坐标）
function YoloNcnn.点像素(px, py)
	local s = YoloNcnn.缩放 or 1
	tap(math.ceil(px / s), math.ceil(py / s))
end

-- 框中心（像素坐标）
function YoloNcnn.中心(box)
	local ox, oy = 0, 0
	if YoloNcnn.最后区域 then
		ox, oy = YoloNcnn.最后区域[1], YoloNcnn.最后区域[2]
	end
	return math.floor(box.x + box.w / 2 + ox), math.floor(box.y + box.h / 2 + oy)
end

function YoloNcnn.找(boxes, label)
	for _, b in ipairs(boxes or {}) do
		if b.label == label then return b end
	end
	return nil
end
