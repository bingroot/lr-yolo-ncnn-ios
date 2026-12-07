-- ============================================================
-- Clip.lua —— 懒人精灵 iOS 版 Chinese-CLIP（ncnn + dynlib）
--
-- 依赖 yolo插件封装.lua（YoloNcnn）：
--   require('yolo插件封装'); require('Clip')
--
-- 模型目录（默认 getWorkPath()/chajian/yolo/clip）：
--   back.ncnn.param/bin     图像主干
--   qkv.ncnn.param/bin      qkv 投影
--   proj.ncnn.param/bin     c_proj
--   text.ncnn.param/bin     文本编码器
--   pos.bin                 位置编码 50x2048 float32
--   vocab.txt               BERT 词表（21130 行）
-- ============================================================

Clip = {
	图像句柄 = nil,
	文本句柄 = nil,
	结果文件 = nil,
	词表 = nil,
	词表路径 = nil,
	CLS = nil, SEP = nil, UNK = nil, PAD = 0,
	最大长度 = 52,
}

local function _lib()
	if YoloNcnn == nil or YoloNcnn.库 == nil then
		print("[Clip] 先调用 YoloNcnn.加载(dylib)")
		return nil
	end
	return YoloNcnn.库
end

local function _读结果()
	local ok, s = pcall(readFile, Clip.结果文件)
	if ok and type(s) == "string" and #s > 0 then
		local ok2, t = pcall(jsonLib.decode, s)
		if ok2 and type(t) == "table" then return t end
	end
	return nil
end

local function _范数(v)
	local s = 0
	for i = 1, #v do s = s + v[i] * v[i] end
	return math.sqrt(s)
end

-- 词表
function Clip.加载词表(路径)
	local ok, txt = pcall(readFile, 路径)
	if not ok or type(txt) ~= "string" or #txt == 0 then
		print("[Clip] 读取词表失败:", 路径)
		return false
	end
	local m = {}
	local i = 0
	for line in txt:gmatch("[^\r\n]+") do
		m[line] = i
		i = i + 1
	end
	Clip.词表 = m
	Clip.词表路径 = 路径
	Clip.CLS = m["[CLS]"] or 101
	Clip.SEP = m["[SEP]"] or 102
	Clip.UNK = m["[UNK]"] or 100
	Clip.PAD = m["[PAD]"] or 0
	print(string.format("[Clip] 词表 %d 行 CLS=%s SEP=%s UNK=%s",
		i, tostring(Clip.CLS), tostring(Clip.SEP), tostring(Clip.UNK)))
	return true
end

-- 加载插件和模型
function Clip.加载(目录)
	local dir = 目录 or (getWorkPath() .. "/chajian/yolo/clip")
	local lib = _lib()
	if lib == nil then return false end
	print("[Clip] 模型目录 = " .. dir)

	-- 先检查文件，缺什么直接说清楚
	local 需要 = {
		"back.ncnn.param", "back.ncnn.bin",
		"qkv.ncnn.param", "qkv.ncnn.bin",
		"proj.ncnn.param", "proj.ncnn.bin",
		"pos.bin",
		"text.ncnn.param", "text.ncnn.bin",
		"vocab.txt",
	}
	local 缺 = 0
	for _, n in ipairs(需要) do
		local p = dir .. "/" .. n
		local sz = 0
		pcall(function() sz = fileSize(p) or 0 end)
		if sz <= 0 then
			缺 = 缺 + 1
			print("[Clip] 缺文件: " .. p)
		end
	end
	if 缺 > 0 then
		print("[Clip] 有 " .. 缺 .. " 个文件缺失/为空，先把模型拷到上面这个目录")
		return false
	end

	local declares = {
		{ "nx_clip_image_init", "int", { "string", "string", "string", "string", "string", "string", "string" } },
		{ "nx_clip_text_init", "int", { "string", "string" } },
		{ "nx_clip_image_f", "int", { "int", "string" } },
		{ "nx_clip_text_f", "int", { "int", "string" } },
		{ "nx_clip_release_all", "void", {} },
	}
	for _, d in ipairs(declares) do
		pcall(function() lib:declare(d[1], d[2], d[3]) end)
	end

	Clip.结果文件 = (YoloNcnn.工作目录 or getWorkPath()) .. "/nx_result.json"
	if YoloNcnn.可用 and YoloNcnn.可用["nx_set_result_path"] then
		pcall(function() lib:call("nx_set_result_path", Clip.结果文件) end)
	end

	Clip.图像句柄 = lib:call("nx_clip_image_init",
		dir .. "/back.ncnn.param", dir .. "/back.ncnn.bin",
		dir .. "/qkv.ncnn.param", dir .. "/qkv.ncnn.bin",
		dir .. "/proj.ncnn.param", dir .. "/proj.ncnn.bin",
		dir .. "/pos.bin")
	if Clip.图像句柄 == nil or Clip.图像句柄 == 0 then
		print("[Clip] 图像模型加载失败: " .. tostring(YoloNcnn.lastError()))
		return false
	end
	Clip.文本句柄 = lib:call("nx_clip_text_init",
		dir .. "/text.ncnn.param", dir .. "/text.ncnn.bin")
	if Clip.文本句柄 == nil or Clip.文本句柄 == 0 then
		print("[Clip] 文本模型加载失败: " .. tostring(YoloNcnn.lastError()))
		return false
	end
	if Clip.词表 == nil then
		Clip.加载词表(dir .. "/vocab.txt")
	end
	print("[Clip] 模型加载完成 目录=" .. dir)
	return true
end

-- ---------------- WordPiece 分词 ----------------
local function _是ASCII(c)
	return c:byte() and c:byte() < 128
end

local function _词表id(tok)
	if Clip.词表 == nil then return Clip.UNK end
	local v = Clip.词表[tok]
	if v ~= nil and v < 21128 then return v end
	return nil
end

local function _wordpiece(word)
	local ids = {}
	if Clip.词表 == nil then return ids end
	local i, n = 1, #word
	local first = true
	while i <= n do
		local endp = n
		local found = nil
		while endp >= i do
			local sub = word:sub(i, endp)
			local cand = first and sub or ("##" .. sub)
			local id = _词表id(cand)
			if id ~= nil then
				found = { id = id, len = endp - i + 1 }
				break
			end
			endp = endp - 1
		end
		if found == nil then
			-- 整词不在表里，退化为未知
			ids[#ids + 1] = Clip.UNK
			return ids
		end
		ids[#ids + 1] = found.id
		i = i + found.len
		first = false
	end
	return ids
end

-- 返回 ids 表（含 CLS/SEP，长度 <= 52）
function Clip.分词(文本)
	local ids = {}
	if Clip.CLS then ids[#ids + 1] = Clip.CLS end
	local s = tostring(文本 or "")
	s = s:gsub("\r", " "):gsub("\n", " "):gsub("\t", " ")
	s = s:gsub("[\1-\31]", "")

	local i, n = 1, #s
	-- 先按 ASCII 单词聚合，中文/标点逐字
	while i <= n and #ids < Clip.最大长度 - 1 do
		local ch = s:sub(i, i)
		local b = ch:byte()
		if b == 32 then
			i = i + 1
		elseif b and b < 128 then
			if ch:match("[%w%p]") and not ch:match("[%w]") then
				-- ASCII 标点单独一个 token
				local id = _词表id(ch)
				ids[#ids + 1] = id or Clip.UNK
				i = i + 1
			else
				local w = s:sub(i):match("^[A-Za-z0-9]+") or ch
				local lower = w:lower()
				local wid = _词表id(lower)
				if wid ~= nil then
					ids[#ids + 1] = wid
				else
					for _, id in ipairs(_wordpiece(lower)) do ids[#ids + 1] = id end
				end
				i = i + #w
			end
		else
			-- UTF-8 多字节字符（中文/全角标点）逐字
			local len = 1
			if b >= 0xF0 then len = 4 elseif b >= 0xE0 then len = 3 elseif b >= 0xC0 then len = 2 end
			local c = s:sub(i, i + len - 1)
			local id = _词表id(c)
			ids[#ids + 1] = id or Clip.UNK
			i = i + len
		end
	end
	if Clip.SEP then ids[#ids + 1] = Clip.SEP end
	-- 补齐到 52
	while #ids < Clip.最大长度 do ids[#ids + 1] = Clip.PAD end
	return ids
end

-- ---------------- 特征 ----------------
-- 图片特征：传路径
function Clip.图片特征(路径)
	local lib = _lib()
	if lib == nil or Clip.图像句柄 == nil then return nil end
	local ok = lib:call("nx_clip_image_f", Clip.图像句柄, 路径)
	if ok ~= 1 then
		print("[Clip] 图片特征失败: " .. tostring(YoloNcnn.lastError()))
		return nil
	end
	local feat = _读结果()
	if feat == nil then return nil end
	local n = _范数(feat)
	if n ~= n then
		print(string.format("[Clip] 图像特征出现 NaN，前3值=[%s %s %s]",
			tostring(feat[1]), tostring(feat[2]), tostring(feat[3]))
	)
	end
	if n ~= n or n <= 0 then
		local okd, dbg = pcall(readFile, Clip.结果文件 .. ".debug")
		if okd and type(dbg) == "string" then
			print("[Clip] 图像各阶段 norm: " .. dbg)
		end
	end
	return feat
end

-- 文本特征：传文本，或传 ids 表
function Clip.文本特征(文本或ids)
	local lib = _lib()
	if lib == nil or Clip.文本句柄 == nil then return nil end
	local ids
	if type(文本或ids) == "string" then
		ids = Clip.分词(文本或ids)
	elseif type(文本或ids) == "table" then
		ids = 文本或ids
	else
		return nil
	end
	local dir = YoloNcnn.工作目录 or getWorkPath()
	local path = dir .. "/clip_ids.txt"
	writeFile(path, table.concat(ids, " "))
	local ok = lib:call("nx_clip_text_f", Clip.文本句柄, path)
	if ok ~= 1 then
		print("[Clip] 文本特征失败: " .. tostring(YoloNcnn.lastError()))
		return nil
	end
	return _读结果()
end

local function _范数(v)
	local s = 0
	for i = 1, #v do s = s + v[i] * v[i] end
	return math.sqrt(s)
end

function Clip.相似度(a, b)
	if a == nil or b == nil then return 0 end
	local s, na, nb = 0, 0, 0
	local n = math.min(#a, #b)
	for i = 1, n do
		s = s + a[i] * b[i]
		na = na + a[i] * a[i]
		nb = nb + b[i] * b[i]
	end
	if na <= 0 or nb <= 0 then
		print(string.format("[Clip] 相似度为0：norm(a)=%.4f norm(b)=%.4f", math.sqrt(na), math.sqrt(nb)))
		return 0
	end
	return s / (math.sqrt(na) * math.sqrt(nb))
end

-- ---------------- 六宫格找图 ----------------
-- 返回 { {cell=.., score=..}, ... } 按分数降序
function Clip.六宫格(zb, 描述, ROWS, COLS)
	ROWS = ROWS or 2
	COLS = COLS or 3
	local text = Clip.文本特征(描述)
	if text == nil then return {} end
	print(string.format("[Clip] 文本norm=%.4f 描述=%s", _范数(text), tostring(描述)))

	local x1, y1, x2, y2 = zb[1], zb[2], zb[3], zb[4]
	local cw, ch = (x2 - x1) / COLS, (y2 - y1) / ROWS
	local dir = YoloNcnn.工作目录 or getWorkPath()
	local res = {}

	for r = 0, ROWS - 1 do
		for c = 0, COLS - 1 do
			local img = QImage.new()
			if img ~= nil then
				local sx = math.floor(x1 + c * cw)
				local sy = math.floor(y1 + r * ch)
				local ok = img:snapShot(sx, sy, sx + math.floor(cw), sy + math.floor(ch))
				if ok then
					local p = string.format("%s/clip_cell_%d_%d.png", dir, r, c)
					if img:save(p) then
						local feat = Clip.图片特征(p)
						if feat ~= nil then
							local score = Clip.相似度(feat, text)
							print(string.format("[Clip] 格%d norm=%.4f score=%.4f",
								r * COLS + c + 1, _范数(feat), score))
							res[#res + 1] = { cell = r * COLS + c + 1, score = score }
						end
					end
				end
			end
		end
	end
	table.sort(res, function(a, b) return a.score > b.score end)
	if #res > 0 then
		print(string.format("[Clip] 六宫格匹配 %s -> 最高 %.3f (第%d格)", 描述, res[1].score, res[1].cell))
	end
	return res
end

function Clip.释放()
	local lib = _lib()
	if lib then pcall(function() lib:call("nx_clip_release_all") end) end
	Clip.图像句柄, Clip.文本句柄 = nil, nil
end
