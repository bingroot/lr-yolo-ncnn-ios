// ============================================================================
// YoloNcnn —— 懒人精灵 iOS ncnn YOLO 插件（dylib）
//
// 对标安卓 don.yolo 插件：
//   init(param, bin, labels) / initEx(param, bin, labels, size, threads)
//   setNorm / setClsCrop / detect(handle, pngPath, conf, nms) / classify(handle, pngPath, topk)
//   release / releaseAll / lastError / info
//
// iOS 差异：图片以 PNG 文件路径传入（Lua 侧 QImage:save 后调用），
//           这里用 UIKit/CoreGraphics 解码，不依赖 stb/liblpng。
//
// 模型约定（已按你给的 param 核对）：
//   检测模型 out0 = (8400, 4+nc)，box 已在图内解码为 cx,cy,w,h，class 分数已 Sigmoid
//   分类模型 out0 = logits（InnerProduct），本插件做 softmax + topk
// ============================================================================

#import <Foundation/Foundation.h>
#import <UIKit/UIKit.h>
#import <CoreGraphics/CoreGraphics.h>

#include "net.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct Model {
    ncnn::Net net;
    bool is_cls = false;
    int input_size = 640;
    int threads = 2;
    int cls_crop = 0;      // 0 拉伸 / 1 居中裁成正方形
    int norm_mode = 0;     // 0 yolo(0~1) / 1 分类(默认 [-1,1])
    bool has_obj = false;  // 输出是否带 objectness（v5 类）
    float mean_vals[3] = {0.f, 0.f, 0.f};
    float norm_vals[3] = {1.f / 255.f, 1.f / 255.f, 1.f / 255.f};
    std::vector<std::string> labels;
    std::string input_name = "in0";
    std::string output_name = "out0";
};

std::mutex g_mtx;
std::map<int, Model*> g_models;
std::atomic<int> g_next{1};
thread_local std::string g_out;
thread_local std::string g_err;

// 结果文件路径：给“字符串返回不生效”的环境用的备用通道
std::string g_result_path = "nx_result.json";

int write_result(const std::string& js) {
    FILE* f = fopen(g_result_path.c_str(), "wb");
    if (!f) return 0;
    size_t n = fwrite(js.data(), 1, js.size(), f);
    fclose(f);
    return (n == js.size()) ? 1 : 0;
}

int write_result_to(const std::string& path, const std::string& js) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return 0;
    size_t n = fwrite(js.data(), 1, js.size(), f);
    fclose(f);
    return (n == js.size()) ? 1 : 0;
}

float mat_norm(const float* p, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += (double)p[i] * p[i];
    return (float)std::sqrt(s);
}

void clip_debug_norms(float a, float b, float c, float d, float e) {
    char buf[256];
    snprintf(buf, sizeof(buf),
             "{\"feat\":%.4f,\"seq\":%.4f,\"qkv\":%.4f,\"att\":%.4f,\"out\":%.4f}",
             a, b, c, d, e);
    write_result_to(g_result_path + ".debug", std::string(buf));
}

// ---------------------------------------------------------------- 工具
void set_err(const char* msg) { g_err = msg ? msg : ""; }

Model* get_model(int handle) {
    std::lock_guard<std::mutex> lk(g_mtx);
    auto it = g_models.find(handle);
    return it == g_models.end() ? nullptr : it->second;
}

std::vector<std::string> load_labels(const char* path) {
    std::vector<std::string> v;
    if (!path || !path[0]) return v;
    FILE* f = fopen(path, "rb");
    if (!f) return v;
    std::string all;
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) all.append(buf, n);
    fclose(f);

    size_t pos = 0;
    while (pos <= all.size()) {
        size_t nl = all.find('\n', pos);
        std::string line = (nl == std::string::npos) ? all.substr(pos) : all.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (nl == std::string::npos) {
            if (!line.empty()) v.push_back(line);
            break;
        }
        v.push_back(line);  // 保留空行（labels_cjk 第 0 行就是空 label）
        pos = nl + 1;
    }
    return v;
}

void json_escape(std::string& s, const std::string& v) {
    s += '"';
    for (unsigned char c : v) {
        switch (c) {
            case '"': s += "\\\""; break;
            case '\\': s += "\\\\"; break;
            case '\n': s += "\\n"; break;
            case '\r': s += "\\r"; break;
            case '\t': s += "\\t"; break;
            default:
                if (c < 0x20) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    s += tmp;
                } else {
                    s += (char)c;
                }
        }
    }
    s += '"';
}

// ---------------------------------------------------------------- 图像 -> RGB
// 把图片转成 target_w×target_h 的 RGB8 像素：
//   letterbox=true  ：等比缩放 + 灰边(114)居中（检测用）
//   letterbox=false ：拉伸铺满；crop_mode=1 时先居中裁成正方形再拉伸（分类用）
bool make_input(const char* path, int target_w, int target_h, bool letterbox, int crop_mode,
                std::vector<unsigned char>& rgb, int* out_orig_w, int* out_orig_h,
                float* out_scale, int* out_pad_x, int* out_pad_y) {
    @autoreleasepool {
        NSString* ns = [NSString stringWithUTF8String:path];
        UIImage* img = [UIImage imageWithContentsOfFile:ns];
        CGImageRef cg = img ? img.CGImage : NULL;
        if (!cg) {
            set_err("image load failed");
            return false;
        }

        int sw = (int)CGImageGetWidth(cg);
        int sh = (int)CGImageGetHeight(cg);
        if (sw <= 0 || sh <= 0) {
            set_err("image size invalid");
            return false;
        }
        if (out_orig_w) *out_orig_w = sw;
        if (out_orig_h) *out_orig_h = sh;

        int dw = target_w, dh = target_h, dx = 0, dy = 0;
        float scale = 1.f;
        if (letterbox) {
            scale = std::min((float)target_w / sw, (float)target_h / sh);
            dw = std::max(1, (int)std::round(sw * scale));
            dh = std::max(1, (int)std::round(sh * scale));
            dx = (target_w - dw) / 2;
            dy = (target_h - dh) / 2;
        }
        if (out_scale) *out_scale = scale;
        if (out_pad_x) *out_pad_x = dx;
        if (out_pad_y) *out_pad_y = dy;

        CGImageRef draw_cg = cg;
        CGImageRef cropped = NULL;
        if (!letterbox && crop_mode == 1) {
            int side = std::min(sw, sh);
            cropped = CGImageCreateWithImageInRect(
                cg, CGRectMake((sw - side) / 2, (sh - side) / 2, side, side));
            if (cropped) draw_cg = cropped;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        std::vector<unsigned char> rgba((size_t)target_w * target_h * 4, 114);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), target_w, target_h, 8,
                                                 (size_t)target_w * 4, cs,
                                                 kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(cs);
        if (!ctx) {
            if (cropped) CGImageRelease(cropped);
            set_err("bitmap context failed");
            return false;
        }

        CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
        CGContextTranslateCTM(ctx, 0, target_h);
        CGContextScaleCTM(ctx, 1, -1);
        if (letterbox) {
            CGContextDrawImage(ctx, CGRectMake(dx, dy, dw, dh), draw_cg);
        } else {
            CGContextDrawImage(ctx, CGRectMake(0, 0, target_w, target_h), draw_cg);
        }
        CGContextRelease(ctx);
        if (cropped) CGImageRelease(cropped);

        rgb.resize((size_t)target_w * target_h * 3);
        const unsigned char* p = rgba.data();
        unsigned char* q = rgb.data();
        size_t total = (size_t)target_w * target_h;
        for (size_t i = 0; i < total; ++i) {
            q[i * 3 + 0] = p[i * 4 + 0];
            q[i * 3 + 1] = p[i * 4 + 1];
            q[i * 3 + 2] = p[i * 4 + 2];
        }
        return true;
    }
}

// ---------------------------------------------------------------- NMS
struct Box {
    float x1, y1, x2, y2, score;
    int cls;
};

float iou(const Box& a, const Box& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.f, xx2 - xx1);
    float h = std::max(0.f, yy2 - yy1);
    float inter = w * h;
    float area_a = std::max(0.f, a.x2 - a.x1) * std::max(0.f, a.y2 - a.y1);
    float area_b = std::max(0.f, b.x2 - b.x1) * std::max(0.f, b.y2 - b.y1);
    return inter / (area_a + area_b - inter + 1e-9f);
}

std::vector<Box> nms_per_class(std::vector<Box>& in, float nms_thresh) {
    std::vector<Box> out;
    if (in.empty()) return out;
    // 按类别分组
    std::map<int, std::vector<Box>> groups;
    for (auto& b : in) groups[b.cls].push_back(b);

    for (auto& kv : groups) {
        auto& boxes = kv.second;
        std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
        std::vector<int> keep;
        std::vector<bool> dead(boxes.size(), false);
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (dead[i]) continue;
            keep.push_back((int)i);
            for (size_t j = i + 1; j < boxes.size(); ++j) {
                if (dead[j]) continue;
                if (iou(boxes[i], boxes[j]) > nms_thresh) dead[j] = true;
            }
        }
        for (int i : keep) out.push_back(boxes[i]);
    }
    std::sort(out.begin(), out.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
    return out;
}

}  // namespace

// ============================================================================
// C ABI
// ============================================================================
extern "C" {

int nx_init_ex(const char* param, const char* bin, const char* labels, int input_size, int threads);

int nx_init(const char* param, const char* bin, const char* labels) {
    return nx_init_ex(param, bin, labels, 0, 2);
}

int nx_init_ex(const char* param, const char* bin, const char* labels, int input_size, int threads) {
    if (!param || !bin) {
        set_err("param/bin is null");
        return 0;
    }
    Model* m = new Model();
    m->is_cls = (input_size > 0);
    m->input_size = (input_size > 0) ? input_size : 640;
    m->threads = (threads > 0) ? threads : 2;
    m->net.opt.num_threads = m->threads;
#if NCNN_VULKAN
    m->net.opt.use_vulkan_compute = false;
#endif

    if (labels && labels[0]) m->labels = load_labels(labels);

    if (m->net.load_param(param) != 0) {
        delete m;
        set_err("load_param failed");
        return 0;
    }
    if (m->net.load_model(bin) != 0) {
        delete m;
        set_err("load_model failed");
        return 0;
    }
    {
        const std::vector<const char*>& in_names = m->net.input_names();
        if (!in_names.empty() && in_names[0]) m->input_name = in_names[0];
        const std::vector<const char*>& out_names = m->net.output_names();
        if (!out_names.empty() && out_names[0]) m->output_name = out_names[0];
    }

    // 分类模型默认归一化到 [-1,1]；检测模型 0~1
    if (m->is_cls) {
        m->norm_mode = 1;
        m->mean_vals[0] = m->mean_vals[1] = m->mean_vals[2] = 127.5f;
        m->norm_vals[0] = m->norm_vals[1] = m->norm_vals[2] = 1.f / 127.5f;
    } else {
        m->norm_mode = 0;
        m->mean_vals[0] = m->mean_vals[1] = m->mean_vals[2] = 0.f;
        m->norm_vals[0] = m->norm_vals[1] = m->norm_vals[2] = 1.f / 255.f;
    }

    int id = g_next.fetch_add(1);
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        g_models[id] = m;
    }
    g_err.clear();
    return id;
}

void nx_set_norm(int handle, int mode) {
    Model* m = get_model(handle);
    if (!m) return;
    if (mode == 0) {  // yolo: 0~1
        m->norm_mode = 0;
        m->mean_vals[0] = m->mean_vals[1] = m->mean_vals[2] = 0.f;
        m->norm_vals[0] = m->norm_vals[1] = m->norm_vals[2] = 1.f / 255.f;
    } else {  // 分类: [-1,1]
        m->norm_mode = 1;
        m->mean_vals[0] = m->mean_vals[1] = m->mean_vals[2] = 127.5f;
        m->norm_vals[0] = m->norm_vals[1] = m->norm_vals[2] = 1.f / 127.5f;
    }
}

// 校准用：直接指定 mean / norm（r,g,b 各 3 个）
void nx_set_norm_value(int handle, float mr, float mg, float mb, float nr, float ng, float nb) {
    Model* m = get_model(handle);
    if (!m) return;
    m->mean_vals[0] = mr;
    m->mean_vals[1] = mg;
    m->mean_vals[2] = mb;
    m->norm_vals[0] = nr;
    m->norm_vals[1] = ng;
    m->norm_vals[2] = nb;
}

void nx_set_cls_crop(int handle, int mode) {
    Model* m = get_model(handle);
    if (m) m->cls_crop = mode;
}

void nx_set_input_size(int handle, int size) {
    Model* m = get_model(handle);
    if (m && size > 0) m->input_size = size;
}

void nx_set_has_obj(int handle, int has) {
    Model* m = get_model(handle);
    if (m) m->has_obj = (has != 0);
}

const char* nx_last_error() {
    static thread_local std::string s;
    s = g_err;
    return s.c_str();
}

const char* nx_info(int handle) {
    Model* m = get_model(handle);
    if (!m) return "{}";
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"input\":%d,\"cls\":%d,\"labels\":%d,\"threads\":%d,\"obj\":%d}",
             m->input_size, m->is_cls ? 1 : 0, (int)m->labels.size(), m->threads,
             m->has_obj ? 1 : 0);
    g_out = buf;
    return g_out.c_str();
}

const char* nx_detect(int handle, const char* png_path, float conf_thresh, float nms_thresh) {
    g_out = "[]";
    Model* m = get_model(handle);
    if (!m) {
        set_err("bad handle");
        return g_out.c_str();
    }
    if (!png_path || !png_path[0]) {
        set_err("png path is null");
        return g_out.c_str();
    }

    std::vector<unsigned char> rgb;
    int ow = 0, oh = 0, pad_x = 0, pad_y = 0;
    float scale = 1.f;
    if (!make_input(png_path, m->input_size, m->input_size, true, 0, rgb, &ow, &oh, &scale, &pad_x, &pad_y)) {
        return g_out.c_str();
    }

    ncnn::Mat in = ncnn::Mat::from_pixels(rgb.data(), ncnn::Mat::PIXEL_RGB, m->input_size, m->input_size);
    in.substract_mean_normalize(m->mean_vals, m->norm_vals);

    ncnn::Extractor ex = m->net.create_extractor();
    ex.input(m->input_name.c_str(), in);

    ncnn::Mat out;
    if (ex.extract(m->output_name.c_str(), out) != 0 || out.empty()) {
        set_err("extract output failed");
        return g_out.c_str();
    }
    if (out.dims != 2) {
        set_err("output is not 2D");
        return g_out.c_str();
    }

    int w = out.w, h = out.h;
    int C, N;
    bool channel_major;
    if (w > h) {
        C = h;
        N = w;
        channel_major = true;
    } else {
        C = w;
        N = h;
        channel_major = false;
    }

    int nc = C - 4 - (m->has_obj ? 1 : 0);
    if (nc <= 0) {
        set_err("class count invalid");
        return g_out.c_str();
    }

    const float* od = (const float*)out.data;
    auto at = [&](int n, int c) -> float {
        return channel_major ? od[(size_t)c * N + n] : od[(size_t)n * C + c];
    };

    std::vector<Box> boxes;
    boxes.reserve(256);

    for (int i = 0; i < N; ++i) {
        float cx = at(i, 0), cy = at(i, 1), bw = at(i, 2), bh = at(i, 3);
        float obj = m->has_obj ? at(i, 4) : 1.f;
        int best_cls = 0;
        float best_score = 0.f;
        int cs = 4 + (m->has_obj ? 1 : 0);
        for (int c = 0; c < nc; ++c) {
            float s = at(i, cs + c);
            if (s > best_score) {
                best_score = s;
                best_cls = c;
            }
        }
        float score = obj * best_score;
        if (score < conf_thresh || bw <= 0 || bh <= 0) continue;

        float x1 = cx - bw / 2.f, y1 = cy - bh / 2.f;
        float x2 = cx + bw / 2.f, y2 = cy + bh / 2.f;
        // 去掉 letterbox 边距、还原缩放
        x1 = (x1 - pad_x) / scale;
        y1 = (y1 - pad_y) / scale;
        x2 = (x2 - pad_x) / scale;
        y2 = (y2 - pad_y) / scale;
        x1 = std::max(0.f, std::min((float)ow, x1));
        y1 = std::max(0.f, std::min((float)oh, y1));
        x2 = std::max(0.f, std::min((float)ow, x2));
        y2 = std::max(0.f, std::min((float)oh, y2));
        if (x2 - x1 < 1.f || y2 - y1 < 1.f) continue;

        Box b;
        b.x1 = x1;
        b.y1 = y1;
        b.x2 = x2;
        b.y2 = y2;
        b.score = score;
        b.cls = best_cls;
        boxes.push_back(b);
    }

    auto kept = nms_per_class(boxes, nms_thresh);

    std::string js = "[";
    for (size_t k = 0; k < kept.size(); ++k) {
        const Box& b = kept[k];
        char head[128];
        snprintf(head, sizeof(head), "%s{\"x\":%d,\"y\":%d,\"w\":%d,\"h\":%d,\"score\":%.4f,\"cls\":%d,\"label\":",
                 (k == 0 ? "" : ","),
                 (int)std::round(b.x1), (int)std::round(b.y1),
                 (int)std::round(b.x2 - b.x1), (int)std::round(b.y2 - b.y1),
                 b.score, b.cls);
        js += head;
        std::string lbl = (b.cls >= 0 && b.cls < (int)m->labels.size()) ? m->labels[b.cls] : std::string();
        json_escape(js, lbl);
        js += "}";
    }
    js += "]";

    g_out = js;
    g_err.clear();
    return g_out.c_str();
}

const char* nx_classify(int handle, const char* png_path, int topk) {
    g_out = "[]";
    Model* m = get_model(handle);
    if (!m) {
        set_err("bad handle");
        return g_out.c_str();
    }
    if (!png_path || !png_path[0]) {
        set_err("png path is null");
        return g_out.c_str();
    }
    if (topk <= 0) topk = 1;
    if (topk > 50) topk = 50;

    std::vector<unsigned char> rgb;
    if (!make_input(png_path, m->input_size, m->input_size, false, m->cls_crop, rgb, nullptr, nullptr,
                    nullptr, nullptr, nullptr)) {
        return g_out.c_str();
    }

    ncnn::Mat in = ncnn::Mat::from_pixels(rgb.data(), ncnn::Mat::PIXEL_RGB, m->input_size, m->input_size);
    in.substract_mean_normalize(m->mean_vals, m->norm_vals);

    ncnn::Extractor ex = m->net.create_extractor();
    ex.input(m->input_name.c_str(), in);

    ncnn::Mat out;
    if (ex.extract(m->output_name.c_str(), out) != 0 || out.empty()) {
        set_err("extract output failed");
        return g_out.c_str();
    }

    int n = (int)(out.w * out.h * out.c);
    if (n <= 0) {
        set_err("output empty");
        return g_out.c_str();
    }
    const float* p = (const float*)out.data;

    // softmax
    float maxv = p[0];
    for (int i = 1; i < n; ++i) maxv = std::max(maxv, p[i]);
    double sum = 0.0;
    std::vector<float> prob(n);
    for (int i = 0; i < n; ++i) {
        prob[i] = (float)std::exp(p[i] - maxv);
        sum += prob[i];
    }
    if (sum <= 0) sum = 1.0;
    for (int i = 0; i < n; ++i) prob[i] = (float)(prob[i] / sum);

    // topk
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    int k = std::min(topk, n);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int a, int b) { return prob[a] > prob[b]; });

    std::string js = "[";
    for (int i = 0; i < k; ++i) {
        int cls = idx[i];
        char head[128];
        snprintf(head, sizeof(head), "%s{\"cls\":%d,\"score\":%.4f,\"label\":", (i == 0 ? "" : ","), cls, prob[cls]);
        js += head;
        std::string lbl = (cls >= 0 && cls < (int)m->labels.size()) ? m->labels[cls] : std::string();
        json_escape(js, lbl);
        js += "}";
    }
    js += "]";

    g_out = js;
    g_err.clear();
    return g_out.c_str();
}

// ============================================================================
// 备用通道：结果写文件
// 某些引擎版本的 dynlib 对 "string" 返回值处理异常（返回空/nil），
// 这组函数把结果写到 nx_set_result_path 指定的文件里，只返回成功与否。
// ============================================================================
void nx_set_result_path(const char* path) {
    if (path && path[0]) g_result_path = path;
}

int nx_info_f(int handle) {
    const char* js = nx_info(handle);
    write_result(js ? js : "{}");
    return 1;
}

int nx_detect_f(int handle, const char* png_path, float conf_thresh, float nms_thresh) {
    const char* js = nx_detect(handle, png_path, conf_thresh, nms_thresh);
    write_result(js ? js : "[]");
    return 1;
}

int nx_classify_f(int handle, const char* png_path, int topk) {
    const char* js = nx_classify(handle, png_path, topk);
    write_result(js ? js : "[]");
    return 1;
}

int nx_last_error_f(void) {
    std::string js = "{\"err\":";
    json_escape(js, g_err);
    js += "}";
    write_result(js);
    return g_err.empty() ? 0 : 1;
}

// ============================================================================
// Chinese-CLIP：图像 / 文本 embedding
//   图像：backbone(ncnn) -> 拼 token -> 加位置编码 -> qkv(ncnn)
//         -> 注意力(32 head, 64 dim, C++) -> c_proj(ncnn) -> 1024 维
//   文本：ids + mask -> text 编码器(ncnn) -> 1024 维
// ============================================================================
struct ClipCtx {
    ncnn::Net back;
    ncnn::Net qkv;
    ncnn::Net proj;
    ncnn::Net text;
    std::vector<float> pos;   // 50 * 2048
};

std::mutex g_clip_mtx;
std::map<int, ClipCtx*> g_clips;
std::atomic<int> g_clip_next{1001};

static ClipCtx* get_clip(int handle) {
    std::lock_guard<std::mutex> lk(g_clip_mtx);
    auto it = g_clips.find(handle);
    if (it == g_clips.end()) return nullptr;
    return it->second;
}

static int write_floats_json(const std::vector<float>& v) {
    std::string js = "[";
    char buf[32];
    for (size_t i = 0; i < v.size(); ++i) {
        snprintf(buf, sizeof(buf), (i ? ",%.6f" : "%.6f"), v[i]);
        js += buf;
    }
    js += "]";
    return write_result(js);
}

static bool read_pos_file(const char* path, std::vector<float>& out, size_t count) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    out.resize(count);
    size_t n = fread(out.data(), sizeof(float), count, f);
    fclose(f);
    return n == count;
}

int nx_clip_image_init(const char* bp, const char* bb,
                       const char* qp, const char* qb,
                       const char* pp, const char* pb,
                       const char* pos_path) {
    ClipCtx* c = new ClipCtx();
    c->back.opt.num_threads = 2;
    c->qkv.opt.num_threads = 2;
    c->proj.opt.num_threads = 2;
    c->text.opt.num_threads = 2;
    int rc = 0;
    rc |= c->back.load_param(bp);
    rc |= c->back.load_model(bb);
    rc |= c->qkv.load_param(qp);
    rc |= c->qkv.load_model(qb);
    rc |= c->proj.load_param(pp);
    rc |= c->proj.load_model(pb);
    if (rc) {
        delete c;
        set_err("clip image models load failed");
        return 0;
    }
    if (!read_pos_file(pos_path, c->pos, 50 * 2048)) {
        delete c;
        set_err("clip pos file invalid");
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_clip_mtx);
    int h = g_clip_next.fetch_add(1);
    g_clips[h] = c;
    g_err.clear();
    return h;
}

int nx_clip_text_init(const char* p, const char* b) {
    ClipCtx* c = new ClipCtx();
    c->text.opt.num_threads = 2;
    if (c->text.load_param(p) || c->text.load_model(b)) {
        delete c;
        set_err("clip text model load failed");
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_clip_mtx);
    int h = g_clip_next.fetch_add(1);
    g_clips[h] = c;
    g_err.clear();
    return h;
}

int nx_clip_image_f(int handle, const char* png_path) {
    ClipCtx* c = get_clip(handle);
    if (!c) { set_err("bad clip handle"); return 0; }

    std::vector<unsigned char> rgb;
    if (!make_input(png_path, 224, 224, false, 0, rgb, nullptr, nullptr, nullptr, nullptr, nullptr)) return 0;

    ncnn::Mat in = ncnn::Mat::from_pixels(rgb.data(), ncnn::Mat::PIXEL_RGB, 224, 224);
    // CLIP 预处理：y = (x - mean*255) * (1/(255*std))，ncnn 的 norm 是“乘”不是“除”
    const float mean_vals[3] = {122.771f, 116.746f, 104.094f};
    const float norm_vals[3] = {0.0145984f, 0.0150072f, 0.0142200f};
    in.substract_mean_normalize(mean_vals, norm_vals);

    ncnn::Extractor ex = c->back.create_extractor();
    ex.input("in0", in);
    ncnn::Mat feat;
    if (ex.extract("out0", feat) != 0 || feat.empty()) { set_err("clip backbone extract failed"); return 0; }
    if (feat.c != 2048 || feat.w * feat.h != 49) {
        set_err("clip backbone shape unexpected");
        clip_debug_norms(mat_norm((const float*)feat.data, feat.c * feat.w * feat.h), -1, -1, -1, -1);
        return 0;
    }
    float n_feat = mat_norm((const float*)feat.data, (size_t)feat.c * feat.w * feat.h);

    std::vector<float> seq((size_t)50 * 2048, 0.f);
    for (int ch = 0; ch < 2048; ++ch) {
        const float* p = feat.channel(ch);
        float sum = 0.f;
        for (int t = 0; t < 49; ++t) {
            sum += p[t];
            seq[(size_t)(t + 1) * 2048 + ch] = p[t];
        }
        seq[ch] = sum / 49.f;
    }
    for (size_t i = 0; i < seq.size(); ++i) seq[i] += c->pos[i];
    float n_seq = mat_norm(seq.data(), seq.size());

    ncnn::Mat seqmat(2048, 50);
    memcpy(seqmat.data, seq.data(), seq.size() * sizeof(float));

    ncnn::Extractor ex2 = c->qkv.create_extractor();
    ex2.input("in0", seqmat);
    ncnn::Mat qkv;
    if (ex2.extract("out0", qkv) != 0 || qkv.empty()) {
        set_err("clip qkv extract failed");
        clip_debug_norms(n_feat, n_seq, -1, -1, -1);
        return 0;
    }
    float n_qkv = mat_norm((const float*)qkv.data, (size_t)qkv.w * qkv.h);
    if (qkv.w != 2048 || qkv.h < 150) { set_err("clip qkv shape unexpected"); return 0; }

    const float* qd = (const float*)qkv.data;
    const float* kd = qd + (size_t)50 * 2048;
    const float* vd = qd + (size_t)100 * 2048;
    const float sigma = 0.35355339059327373f;   // 64^-0.25
    const int H = 32, D = 64, T = 50;

    std::vector<float> att((size_t)H * D, 0.f);
    std::vector<float> sc(T);
    for (int h = 0; h < H; ++h) {
        float best = -1e30f;
        for (int t = 0; t < T; ++t) {
            float s = 0.f;
            const float* kr = kd + (size_t)t * 2048 + h * D;
            for (int d = 0; d < D; ++d) s += (qd[h * D + d] * sigma) * (kr[d] * sigma);
            sc[t] = s;
            if (s > best) best = s;
        }
        float sum = 0.f;
        for (int t = 0; t < T; ++t) { sc[t] = std::exp(sc[t] - best); sum += sc[t]; }
        if (sum <= 0.f) sum = 1.f;
        for (int t = 0; t < T; ++t) sc[t] /= sum;
        for (int d = 0; d < D; ++d) {
            float acc = 0.f;
            for (int t = 0; t < T; ++t) acc += sc[t] * vd[(size_t)t * 2048 + h * D + d];
            att[h * D + d] = acc;
        }
    }

    ncnn::Mat fin(2048);
    memcpy(fin.data, att.data(), 2048 * sizeof(float));
    ncnn::Extractor ex3 = c->proj.create_extractor();
    ex3.input("in0", fin);
    ncnn::Mat out;
    if (ex3.extract("out0", out) != 0 || out.empty()) {
        set_err("clip proj extract failed");
        clip_debug_norms(n_feat, n_seq, n_qkv, mat_norm(att.data(), att.size()), -1);
        return 0;
    }
    float n_att = mat_norm(att.data(), att.size());

    std::vector<float> res(1024);
    for (int i = 0; i < 1024; ++i) res[i] = ((const float*)out.data)[i];
    float n_out = mat_norm(res.data(), res.size());
    clip_debug_norms(n_feat, n_seq, n_qkv, n_att, n_out);
    g_err.clear();
    return write_floats_json(res);
}

int nx_clip_text_f(int handle, const char* ids_path) {
    ClipCtx* c = get_clip(handle);
    if (!c) { set_err("bad clip handle"); return 0; }

    FILE* f = fopen(ids_path, "rb");
    if (!f) { set_err("clip ids file open failed"); return 0; }
    int ids[52];
    for (int i = 0; i < 52; ++i) ids[i] = 0;
    for (int i = 0; i < 52; ++i) {
        int v = 0;
        if (fscanf(f, "%d", &v) != 1) break;
        ids[i] = v;
    }
    fclose(f);

    ncnn::Mat in0(52);
    ncnn::Mat in1(52);
    int* ip = (int*)in0.data;
    float* fp = (float*)in1.data;
    for (int i = 0; i < 52; ++i) {
        ip[i] = ids[i];
        fp[i] = (ids[i] != 0) ? 1.f : 0.f;
    }

    ncnn::Extractor ex = c->text.create_extractor();
    ex.input("in0", in0);
    ex.input("in1", in1);
    ncnn::Mat out;
    if (ex.extract("out0", out) != 0 || out.empty()) { set_err("clip text extract failed"); return 0; }

    std::vector<float> res(1024);
    for (int i = 0; i < 1024; ++i) res[i] = ((const float*)out.data)[i];
    g_err.clear();
    return write_floats_json(res);
}

int nx_version_f(void) {
    std::string js = "{\"ver\":\"clip-debug-2026-12-07\",\"clip\":1,\"diag\":1}";
    write_result(js);
    return 1;
}

void nx_clip_release_all(void) {
    std::lock_guard<std::mutex> lk(g_clip_mtx);
    for (auto& kv : g_clips) delete kv.second;
    g_clips.clear();
}

void nx_release(int handle) {
    Model* m = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        auto it = g_models.find(handle);
        if (it != g_models.end()) {
            m = it->second;
            g_models.erase(it);
        }
    }
    delete m;
}

void nx_release_all() {
    std::map<int, Model*> tmp;
    {
        std::lock_guard<std::mutex> lk(g_mtx);
        tmp.swap(g_models);
    }
    for (auto& kv : tmp) delete kv.second;
}

}  // extern "C"

