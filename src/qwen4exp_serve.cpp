// src/qwen4exp_serve.cpp —— J05：本地端口服务实现（手写 HTTP/1.1 + SSE）。
//
// 设计口径见 src/qwen4exp_serve.hpp 文件头与 docs/engine/design/J-engine.md v2 §6。
// 本文件只做协议与线程编排：解析 HTTP → tokenize → 入 J05 线程安全请求队列 →
// 调度线程（唯一碰调度器/会话/池的线程）跑块 → 发布已确认 token → HTTP 线程写
// 响应/SSE。api 层不做调度决策、不做前缀匹配；取消只透传 request_cancel。
//
// J-wire（J02 前缀 / J03 驱逐接线，默认关）：cfg.prefix_enabled（serveMain 按 env
// QWEN4EXP_PREFIX 解析，要求 QWEN4EXP_PAGED=1）且请求带 domain（字段或
// QWEN4EXP_PREFIX_DOMAIN 默认域）时，调度线程在会话创建时调 J03
// open_session_with_prefix（命中则从检查点续起、只把剩余 prompt 交给调度器），块后
// 在 64 对齐位置调 J03 register_checkpoint，会话结束 unpin；三态/登记/驱逐计数经
// /health.prefix、响应 plan.prefix 与 Server::prefixStats() 透出。开关关 = 不建索引、
// 不调任何前缀/驱逐 API，行为与 J05 相同。
#include "qwen4exp_serve.hpp"
#include "force_baseline.hpp"

#ifndef K04_REPO_ROOT
#define K04_REPO_ROOT "."
#endif

#include "qwen4exp_autotune.hpp"
#include "qwen4exp_evict.hpp"
#include "qwen4exp_guard.hpp"  // VG01 统一预算守卫（serve 全入口接线；env QWEN4EXP_GUARD 默认 0 = 关）
#include "qwen4exp_profile.hpp"  // v2 埋点（QWEN4EXP_PROFILE；默认关零开销）
#include "qwen4exp_hc.hpp"
#include "qwen4exp_prefix.hpp"
#include "qwen4exp_prefix_fp.hpp"
#include "qwen4exp_scheduler.hpp"
#include "qwen4exp_overmem.hpp"  // VC04：五入口参数面 + 加载前预检
#include "qwen4exp_vh01.hpp"     // VH01：存储带宽自测 + 读线程数/单双缓冲默认值 + 超内存证据

#include "buffer.hpp"
#include "device.hpp"
#include "exit_codes.h"
#include "pipeline.hpp"
#include "queue.hpp"
#include "tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace a04 {
namespace serve {
namespace {

// ---------------------------------------------------------------------------
// 小工具：字符串 / JSON
// ---------------------------------------------------------------------------

std::string jsonStr(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 2);
    o.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':
                o += "\\\"";
                break;
            case '\\':
                o += "\\\\";
                break;
            case '\b':
                o += "\\b";
                break;
            case '\f':
                o += "\\f";
                break;
            case '\n':
                o += "\\n";
                break;
            case '\r':
                o += "\\r";
                break;
            case '\t':
                o += "\\t";
                break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    o += buf;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    o.push_back('"');
    return o;
}

// UTF-8 序列长度：1..4 = 合法完整序列；0 = 可能是合法前缀但字节不够（不完整）；
// -1 = 非法字节。
int utf8SeqLen(const std::string& s, std::size_t i) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    if (b < 0x80) return 1;
    int len = 0;
    unsigned char lo = 0x80;
    unsigned char hi = 0xBF;
    if (b >= 0xC2 && b <= 0xDF) {
        len = 2;
    } else if (b == 0xE0) {
        len = 3;
        lo = 0xA0;
    } else if (b >= 0xE1 && b <= 0xEC) {
        len = 3;
    } else if (b == 0xED) {
        len = 3;
        hi = 0x9F;
    } else if (b >= 0xEE && b <= 0xEF) {
        len = 3;
    } else if (b == 0xF0) {
        len = 4;
        lo = 0x90;
    } else if (b >= 0xF1 && b <= 0xF3) {
        len = 4;
    } else if (b == 0xF4) {
        len = 4;
        hi = 0x8F;
    } else {
        return -1;
    }
    if (i + 1 >= s.size()) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if (c1 < lo || c1 > hi) return -1;
    for (int k = 2; k < len; ++k) {
        if (i + static_cast<std::size_t>(k) >= s.size()) return 0;
        const unsigned char ck = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
        if (ck < 0x80 || ck > 0xBF) return -1;
    }
    return len;
}

// 取出 pending 里最长的完整 UTF-8 前缀（按码点切，不按字节切）；不完整尾部留在
// pending 等下一个 token 的字节。非法字节替换为 U+FFFD（保证 JSON 合法 UTF-8）。
std::string takeCompleteUtf8(std::string& pending) {
    std::string out;
    std::size_t i = 0;
    while (i < pending.size()) {
        const int len = utf8SeqLen(pending, i);
        if (len == 0) break;
        if (len < 0) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        out.append(pending, i, static_cast<std::size_t>(len));
        i += static_cast<std::size_t>(len);
    }
    pending.erase(0, i);
    return out;
}

// 结束 flush：剩余字节里非法/不完整序列替换为 U+FFFD。
std::string flushUtf8(std::string& pending) {
    std::string out;
    std::size_t i = 0;
    while (i < pending.size()) {
        const int len = utf8SeqLen(pending, i);
        if (len > 0) {
            out.append(pending, i, static_cast<std::size_t>(len));
            i += static_cast<std::size_t>(len);
        } else if (len < 0) {
            out += "\xEF\xBF\xBD";
            ++i;
        } else {
            out += "\xEF\xBF\xBD";  // 末尾不完整序列 → 一个替换符
            i = pending.size();
        }
    }
    pending.clear();
    return out;
}

std::string sanitizeUtf8(const std::string& bytes) {
    std::string pending = bytes;
    return flushUtf8(pending);
}

// ---- 最小 JSON 解析（对象/数组/字符串/整数/浮点/布尔/null；深度上限 32） ----

struct JVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj };
    Type type = Null;
    bool b = false;
    bool isInt = false;
    long long i = 0;
    std::string s;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal* find(const std::string& key) const {
        if (type != Obj) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

class JParser {
  public:
    explicit JParser(const std::string& text) : src_(text) {}

    bool parse(JVal* out, std::string* error) {
        skipWs();
        if (!parseValue(out, 0)) {
            *error = err_.empty() ? "invalid JSON" : err_;
            return false;
        }
        skipWs();
        if (pos_ != src_.size()) {
            *error = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

  private:
    const std::string& src_;
    std::size_t pos_ = 0;
    std::string err_;

    bool fail(const std::string& msg) {
        if (err_.empty()) err_ = msg + " (at byte " + std::to_string(pos_) + ")";
        return false;
    }
    void skipWs() {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }
    bool parseValue(JVal* out, int depth) {
        if (depth > 32) return fail("JSON nested too deep");
        if (pos_ >= src_.size()) return fail("unexpected end of JSON");
        const char c = src_[pos_];
        if (c == '{') return parseObject(out, depth);
        if (c == '[') return parseArray(out, depth);
        if (c == '"') {
            out->type = JVal::Str;
            return parseString(&out->s);
        }
        if (c == 't') return literal("true", out, JVal::Bool, true);
        if (c == 'f') return literal("false", out, JVal::Bool, false);
        if (c == 'n') return literal("null", out, JVal::Null, false);
        if (c == '-' || (c >= '0' && c <= '9')) return parseNumber(out);
        return fail("unexpected character");
    }
    bool literal(const char* word, JVal* out, JVal::Type type, bool b) {
        const std::size_t n = std::strlen(word);
        if (src_.compare(pos_, n, word) != 0) return fail("invalid literal");
        pos_ += n;
        out->type = type;
        out->b = b;
        return true;
    }
    static void appendUtf8(std::string* out, unsigned cp) {
        if (cp <= 0x7F) {
            out->push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool parseHex4(unsigned* out) {
        if (pos_ + 4 > src_.size()) return fail("truncated \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= static_cast<unsigned>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= static_cast<unsigned>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= static_cast<unsigned>(c - 'A' + 10);
            } else {
                return fail("invalid \\u escape");
            }
        }
        *out = v;
        return true;
    }
    bool parseString(std::string* out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') return fail("expected string");
        ++pos_;
        out->clear();
        while (pos_ < src_.size()) {
            const unsigned char c = static_cast<unsigned char>(src_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20) return fail("control character in string");
            if (c != '\\') {
                out->push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= src_.size()) return fail("unterminated escape");
            const char e = src_[pos_++];
            switch (e) {
                case '"':
                    out->push_back('"');
                    break;
                case '\\':
                    out->push_back('\\');
                    break;
                case '/':
                    out->push_back('/');
                    break;
                case 'b':
                    out->push_back('\b');
                    break;
                case 'f':
                    out->push_back('\f');
                    break;
                case 'n':
                    out->push_back('\n');
                    break;
                case 'r':
                    out->push_back('\r');
                    break;
                case 't':
                    out->push_back('\t');
                    break;
                case 'u': {
                    unsigned cp = 0;
                    if (!parseHex4(&cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u')
                            return fail("missing low surrogate");
                        pos_ += 2;
                        unsigned lo = 0;
                        if (!parseHex4(&lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired low surrogate");
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default:
                    return fail("invalid escape");
            }
        }
        return fail("unterminated string");
    }
    bool parseNumber(JVal* out) {
        const std::size_t start = pos_;
        bool isInt = true;
        if (src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return fail("invalid number");
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return fail("invalid number");
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            isInt = false;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9')
                return fail("invalid number fraction");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            isInt = false;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9')
                return fail("invalid number exponent");
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        const std::string tok = src_.substr(start, pos_ - start);
        out->type = JVal::Num;
        out->isInt = isInt;
        if (isInt) {
            errno = 0;
            char* end = nullptr;
            const long long v = std::strtoll(tok.c_str(), &end, 10);
            if (errno == ERANGE || end == nullptr || *end != '\0')
                return fail("integer out of range");
            out->i = v;
        }
        return true;
    }
    bool parseArray(JVal* out, int depth) {
        out->type = JVal::Arr;
        ++pos_;
        skipWs();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            JVal item;
            skipWs();
            if (!parseValue(&item, depth + 1)) return false;
            out->arr.push_back(std::move(item));
            skipWs();
            if (pos_ >= src_.size()) return fail("unterminated array");
            if (src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']'");
        }
    }
    bool parseObject(JVal* out, int depth) {
        out->type = JVal::Obj;
        ++pos_;
        skipWs();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skipWs();
            std::string key;
            if (!parseString(&key)) return false;
            skipWs();
            if (pos_ >= src_.size() || src_[pos_] != ':') return fail("expected ':'");
            ++pos_;
            skipWs();
            JVal val;
            if (!parseValue(&val, depth + 1)) return false;
            out->obj.emplace_back(std::move(key), std::move(val));
            skipWs();
            if (pos_ >= src_.size()) return fail("unterminated object");
            if (src_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}'");
        }
    }
};

// ---------------------------------------------------------------------------
// HTTP 基础
// ---------------------------------------------------------------------------

const char* reasonPhrase(int status) {
    switch (status) {
        case 200:
            return "OK";
        case 400:
            return "Bad Request";
        case 404:
            return "Not Found";
        case 405:
            return "Method Not Allowed";
        case 409:
            return "Conflict";
        case 413:
            return "Payload Too Large";
        case 415:
            return "Unsupported Media Type";
        case 429:
            return "Too Many Requests";
        case 431:
            return "Request Header Fields Too Large";
        case 500:
            return "Internal Server Error";
        case 503:
            return "Service Unavailable";
        case 505:
            return "HTTP Version Not Supported";
        default:
            return "Error";
    }
}

bool sendAll(int fd, const std::string& data) {
    std::size_t off = 0;
    while (off < data.size()) {
        const ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += static_cast<std::size_t>(n);
    }
    return true;
}

bool sendResponse(int fd, int status, const std::string& contentType, const std::string& body,
                  const std::string& extraHeaders = std::string()) {
    std::string head = "HTTP/1.1 " + std::to_string(status) + " " + reasonPhrase(status) + "\r\n";
    head += "Content-Type: " + contentType + "\r\n";
    head += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    head += "Connection: close\r\n";
    head += extraHeaders;
    head += "\r\n";
    return sendAll(fd, head) && sendAll(fd, body);
}

bool sendError(int fd, int status, const std::string& code, const std::string& message,
               const std::string& extraHeaders = std::string()) {
    const std::string body = "{\"error\":{\"code\":" + jsonStr(code) +
                             ",\"message\":" + jsonStr(message) +
                             ",\"status\":" + std::to_string(status) + "}}";
    return sendResponse(fd, status, "application/json; charset=utf-8", body, extraHeaders);
}

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    const std::string* header(const char* lowerName) const {
        for (const auto& kv : headers) {
            if (kv.first == lowerName) return &kv.second;
        }
        return nullptr;
    }
};

std::string toLower(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim(const std::string& s) {
    std::size_t a = 0;
    std::size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

bool parseUint(const std::string& text, std::uint64_t* out) {
    if (text.empty() || text.size() > 18) return false;
    std::uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + static_cast<std::uint64_t>(c - '0');
    }
    *out = v;
    return true;
}

}  // namespace

// J-wire：前缀观测词表（三态 = J03 Qwen4expRequestOutcome；lookup = J02 Qwen4expPrefixOutcome）。
const char* prefixOutcomeName(engine::Qwen4expRequestOutcome o) {
    switch (o) {
        case engine::Qwen4expRequestOutcome::ComputedNew:
            return "computed_new";
        case engine::Qwen4expRequestOutcome::ResumedFromCheckpoint:
            return "resumed_from_checkpoint";
        case engine::Qwen4expRequestOutcome::RecomputedAfterEviction:
            return "recomputed_after_eviction";
    }
    return "unknown";
}

const char* prefixLookupName(engine::Qwen4expPrefixOutcome o) {
    switch (o) {
        case engine::Qwen4expPrefixOutcome::Disabled:
            return "disabled";
        case engine::Qwen4expPrefixOutcome::Hit:
            return "hit";
        case engine::Qwen4expPrefixOutcome::DomainMiss:
            return "domain_miss";
        case engine::Qwen4expPrefixOutcome::FingerprintMiss:
            return "fingerprint_miss";
        case engine::Qwen4expPrefixOutcome::NoMatch:
            return "no_match";
        case engine::Qwen4expPrefixOutcome::NoCheckpoint:
            return "no_checkpoint";
        case engine::Qwen4expPrefixOutcome::HashCollision:
            return "hash_collision";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Server::Impl
// ---------------------------------------------------------------------------

struct Server::Impl {
    struct Req;
    using ReqPtr = std::shared_ptr<Req>;

    rt::PipelineCache& cache;
    rt::QueueSet& queues;
    rt::BufferPool& pool;
    const engine::Qwen4expPlan& plan;
    const engine::Qwen4expWeights& weights;
    ServeConfig config;
    TokenizerHooks hooks;

    std::atomic<bool> stopping{false};
    std::atomic<bool> started{false};
    std::atomic<int> ready_state{0};  // 0 loading / 1 ready / 2 error
    mutable std::mutex ready_mu;
    std::string ready_detail;
    // K04 autotune：/health 的 "autotune" 字段原文（空 = 不出现；serveMain 仅在 AUTOTUNE=1 时设置）。
    mutable std::mutex autotune_mu;
    std::string autotune_status;

    int listen_fd = -1;
    std::uint16_t bound_port = 0;
    std::string bound_host = "127.0.0.1";

    std::thread accept_thread;
    std::thread sched_thread;
    std::vector<std::thread> workers;

    // accept → HTTP 工作线程
    std::mutex conn_mu;
    std::condition_variable conn_cv;
    std::deque<int> conn_queue;
    // 已 accept、尚未关闭的连接 fd（找茬 N5：关停时把它们的写超时调短，避免
    // 「半开不读的 SSE 客户端」让 join 串行等 workers×5s）。
    std::mutex fd_mu;
    std::vector<int> open_fds;

    // HTTP 线程 → 调度线程：J05 自己的线程安全请求队列（J04 §11 N7 方案 (a)）。
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<ReqPtr> pending;
    bool sched_stop = false;

    // 分词钩子互斥（tok::Tokenizer 是只读的；保护调用避免并发假设）。
    std::mutex tok_mu;

    // 批1 接线（共享模型级资源）：load 期构造的槽位池与预算出参。startReq 每次开会话时
    // 把池转 shared_ptr 挂进会话（attach），预算出参只读复核。空 = off / 未带预算。
    // 多请求共享：池在 Server::Impl 上以 shared_ptr 向量常驻，每个会话 attach 时复制
    // shared_ptr 引用（不移动、不独占），首会话结束不析构池 → 后续会话仍可用。
    std::vector<std::shared_ptr<rt::VESlotPool>> shared_slot_pools;
    engine::OverMemSlotBudget slot_budget;
    engine::OverMemSlotBudget* session_budget = nullptr;  // 批1：execute 期复核入口（可空）

    enum class ReqState { Queued, Running, Done, Cancelled, Failed };

    struct Req {
        std::string id;
        std::uint64_t serial = 0;  // 进程内唯一序号（登记表/快照表同窗口淘汰用）
        std::string payload_key;
        std::vector<std::int32_t> prompt_ids;
        std::uint32_t max_tokens = 0;
        bool stream = false;
        std::uint64_t created_unix = 0;

        mutable std::mutex m;
        std::condition_variable cv;
        ReqState state = ReqState::Queued;
        std::vector<std::int32_t> tokens;
        std::vector<std::string> token_bytes;  // 每 token 的原始字节（可为半个 UTF-8）
        std::string finish_reason;
        bool cancelled = false;
        std::string error_code;
        std::string error_message;
        bool cancel_requested = false;
        engine::Qwen4expSchedJobId job_id = 0;
        std::uint32_t prompt_tokens = 0;
        std::uint64_t blocks_run = 0;
        std::uint32_t session_position = 0;
        std::uint64_t tokens_seen = 0;
        // J-wire 前缀观测（受 req->m 保护；prefix_domain 空 = 本请求不走前缀）。
        std::string prefix_domain;
        std::string prefix_outcome;
        std::string prefix_lookup;
        std::uint32_t prefix_seeded_tokens = 0;
        std::uint64_t prefix_checkpoint_id = 0;
        // 埋点（QWEN4EXP_PROFILE 开时有效；关时恒 0 不参与任何逻辑）。
        std::int64_t prof_req = 0;
        std::int64_t prof_arrival = 0;
        std::int64_t prof_queue_ns = 0;
    };

    // 请求登记表（线程安全）：活动 + 最近完成的（幂等重放）；完成快照与登记表**同窗口
    // 同淘汰**（最近 kCompletedRetention 条，找茬 N1）：id 被淘汰后既不可重放、
    // snapshot() 也返回 false，不存在「旧快照还在、执行却新建请求」的错位。
    static constexpr std::size_t kCompletedRetention = 64;
    struct DoneEntry {
        std::string id;
        std::uint64_t serial = 0;
    };
    struct SnapEntry {
        std::uint64_t serial = 0;
        RequestSnapshot snap;
    };
    mutable std::mutex reg_mu;
    std::unordered_map<std::string, ReqPtr> registry;
    std::deque<DoneEntry> completed_order;
    std::unordered_map<std::string, SnapEntry> completed_snaps;
    std::uint64_t outstanding_count = 0;
    std::atomic<std::uint64_t> outstanding_atomic{0};
    std::atomic<std::uint32_t> active_count{0};
    std::atomic<std::uint64_t> jobs_submitted{0};
    std::atomic<std::uint64_t> jobs_completed{0};
    std::atomic<std::uint64_t> rejected_count{0};
    std::atomic<std::uint64_t> id_seq{0};
    std::atomic<std::uint64_t> serial_seq{0};

    // ---- VG01 统一预算守卫观测（serve 全入口接线；env QWEN4EXP_GUARD 默认 0 = 关）----
    // 守卫默认关时这些计数恒 0、admit/pressure/sample 一律不调用 → serve 行为逐位不变。
    // 调度线程写、任意线程读（原子镜像）。
    // 注：未接 HTTP 路由（无 /debug/guard handler）；guardStatsSnapshot() 当前无调用方（仅定义，属只写不读的观测面，留待观测/接线路由补用）。
    std::atomic<std::uint64_t> guard_admit_calls{0};      // 守卫 admit 调用次数
    std::atomic<std::uint64_t> guard_admit_rejected{0};   // 守卫拒收（超限，不建 job 不入队）
    std::atomic<std::uint64_t> guard_pressure_calls{0};   // 守卫 pressureCheck 调用次数
    std::atomic<std::uint64_t> guard_pressure_evicted{0}; // 压力动作降到 ≤ L（去无引用副本）
    std::atomic<std::uint64_t> guard_pressure_shrunk{0};  // 压力动作降到 ≤ L（缩批）
    std::atomic<std::uint64_t> guard_pressure_paused{0};  // 暂停接收
    std::atomic<std::uint64_t> guard_pressure_terminated{0}; // 终止会话并报错
    std::atomic<std::uint64_t> guard_sample_calls{0};     // 失效采样核对次数
    std::atomic<std::uint64_t> guard_sample_drift{0};     // 失效采样发现漂移次数

    engine::Qwen4expScheduler sched;

    // ---- J-wire：J02 前缀索引 + J03 evictor（仅调度线程访问；prefix_enabled=false 时全空）----
    // 声明顺序：owned_index 先于 owned_evictor（evictor 析构先于索引卸钩子）。
    std::unique_ptr<engine::Qwen4expPrefixIndex> owned_index;
    std::unique_ptr<engine::Qwen4expEvictor> owned_evictor;
    engine::Qwen4expPrefixIndex* prefix_index = nullptr;    // 生效索引（自有或注入）
    engine::Qwen4expEvictor* prefix_evictor = nullptr;      // 生效 evictor（自有或注入）
    // 累计观测（调度线程写、任意线程读 → 原子镜像）。
    std::atomic<std::uint64_t> pf_requests{0};
    std::atomic<std::uint64_t> pf_computed_new{0};
    std::atomic<std::uint64_t> pf_resumed{0};
    std::atomic<std::uint64_t> pf_recomputed{0};
    std::atomic<std::uint64_t> pf_seeded_total{0};
    std::atomic<std::uint64_t> pf_registrations{0};
    std::atomic<std::uint64_t> pf_register_rejected{0};
    std::atomic<std::uint64_t> pf_checkpoints{0};
    std::atomic<std::uint64_t> pf_evictions{0};

    struct Active {
        ReqPtr req;
        engine::Qwen4expSession* session = nullptr;
        engine::Qwen4expSchedJobId job = 0;
        bool prefix_armed = false;            // 本会话走前缀路径且 env 开 → 允许登记检查点
        std::uint64_t pinned_checkpoint = 0;  // J03 pin（命中续起）；会话结束 unpin
        std::uint32_t last_registered_position = 0;  // 本会话最近尝试登记的 64 对齐位置
    };
    std::vector<Active> active;  // 仅调度线程访问

    std::mutex log_mu;
    std::vector<BlockLogEntry> block_log_snapshot;

    // J06：调试压力注入（仅 prefix_enabled 时经 POST /debug/pressure 暴露）。
    // J03 的 apply_pressure 是单写者接口 → 必须由调度线程执行：HTTP 线程登记样本并
    // 唤醒调度线程（q_cv），调度线程在循环顶部执行并把结果写回（dbg_cv 唤醒 HTTP 线程）。
    std::mutex dbg_mu;
    std::condition_variable dbg_cv;
    std::atomic<bool> dbg_pressure_pending{false};
    std::atomic<bool> dbg_pressure_done{false};
    std::uint64_t dbg_pressure_live = 0;   // 受 dbg_mu 保护（置 pending 前写）
    std::uint64_t dbg_pressure_quota = 0;  // 同上
    engine::Qwen4expPressureResult dbg_pressure_result;  // 受 dbg_mu 保护

    Impl(rt::PipelineCache& c, rt::QueueSet& q, rt::BufferPool& p, const engine::Qwen4expPlan& pl,
         const engine::Qwen4expWeights& w, ServeConfig cfg, TokenizerHooks h)
        : cache(c),
          queues(q),
          pool(p),
          plan(pl),
          weights(w),
          config(std::move(cfg)),
          hooks(std::move(h)),
          sched(c, q, p, pl, w) {
        ready_state.store(config.start_ready ? 1 : 0, std::memory_order_release);
        if (config.max_concurrent < 1) config.max_concurrent = 1;
        if (config.max_queue < 1) config.max_queue = 1;
        if (config.max_queue > 64) config.max_queue = 64;
        // 找茬 B1：worker 数下限 = max_queue + 2（控制余量）。长生成请求最多占
        // max_queue 个 worker；余下 2 个保证控制端点（/health、/v1/models、
        // /v1/cancel、DELETE）与第 max_queue+1 个（应 429 的）聊天请求总能拿到
        // worker 被解析与应答，不会被长连接饿死。
        if (config.workers < config.max_queue + 2) config.workers = config.max_queue + 2;
        if (config.workers < 1) config.workers = 1;
        // J-wire：前缀接线（默认 prefix_enabled=false → 不建索引/evictor，零变化）。
        if (config.prefix_enabled) {
            if (config.prefix_index != nullptr) {
                prefix_index = config.prefix_index;
            } else {
                owned_index = std::make_unique<engine::Qwen4expPrefixIndex>(pool);
                prefix_index = owned_index.get();
            }
            if (config.prefix_evictor != nullptr) {
                prefix_evictor = config.prefix_evictor;
            } else {
                owned_evictor = std::make_unique<engine::Qwen4expEvictor>(pool, *prefix_index);
                prefix_evictor = owned_evictor.get();
            }
            syncPrefixStats();
        }
    }

    // 前缀观测快照（任意线程可读：全部来自原子镜像）。
    PrefixStats prefixStatsSnapshot() const {
        PrefixStats s;
        s.enabled = prefix_index != nullptr;
        s.requests = pf_requests.load(std::memory_order_relaxed);
        s.computed_new = pf_computed_new.load(std::memory_order_relaxed);
        s.resumed = pf_resumed.load(std::memory_order_relaxed);
        s.recomputed_after_eviction = pf_recomputed.load(std::memory_order_relaxed);
        s.seeded_tokens_total = pf_seeded_total.load(std::memory_order_relaxed);
        s.registrations = pf_registrations.load(std::memory_order_relaxed);
        s.register_rejected = pf_register_rejected.load(std::memory_order_relaxed);
        s.checkpoints = pf_checkpoints.load(std::memory_order_relaxed);
        s.evictions = pf_evictions.load(std::memory_order_relaxed);
        return s;
    }

    // 前缀观测镜像：从 evictor/index 统计同步（仅调度线程调用）。
    void syncPrefixStats() {
        if (prefix_evictor == nullptr || prefix_index == nullptr) return;
        engine::Qwen4expEvictStats es;
        prefix_evictor->stats(&es);
        pf_requests.store(es.requests_total, std::memory_order_relaxed);
        pf_computed_new.store(es.requests_computed_new, std::memory_order_relaxed);
        pf_resumed.store(es.requests_resumed_checkpoint, std::memory_order_relaxed);
        pf_recomputed.store(es.requests_recomputed_after_eviction, std::memory_order_relaxed);
        pf_seeded_total.store(es.requests_seeded_tokens_total, std::memory_order_relaxed);
        pf_checkpoints.store(prefix_index->checkpoint_count(), std::memory_order_relaxed);
        pf_evictions.store(es.evicted_unreferenced + es.evicted_active, std::memory_order_relaxed);
    }

    ~Impl() { stop(); }

    static bool terminal(ReqState s) {
        return s == ReqState::Done || s == ReqState::Cancelled || s == ReqState::Failed;
    }
    static const char* stateName(ReqState s) {
        switch (s) {
            case ReqState::Queued:
                return "queued";
            case ReqState::Running:
                return "running";
            case ReqState::Done:
                return "done";
            case ReqState::Cancelled:
                return "cancelled";
            case ReqState::Failed:
                return "failed";
        }
        return "unknown";
    }

    RequestSnapshot snapshotLocked(const Req& r) const {
        RequestSnapshot s;
        s.id = r.id;
        s.state = stateName(r.state);
        s.finish_reason = r.finish_reason;
        s.token_ids = r.tokens;
        s.prompt_tokens = r.prompt_tokens;
        s.blocks_run = r.blocks_run;
        s.session_position = r.session_position;
        s.tokens_seen = r.tokens_seen;
        s.cancel_requested = r.cancel_requested;
        s.error_code = r.error_code;
        s.error_message = r.error_message;
        s.prefix_domain = r.prefix_domain;
        s.prefix_outcome = r.prefix_outcome;
        s.prefix_lookup = r.prefix_lookup;
        s.prefix_seeded_tokens = r.prefix_seeded_tokens;
        s.prefix_checkpoint_id = r.prefix_checkpoint_id;
        return s;
    }

    // ---- socket 读写 ----

    // 返回 >0 读到的字节数、0 EOF、-1 错误、-2 stopping。
    int readSome(int fd, char* buf, std::size_t cap, int timeout_ms) {
        for (;;) {
            if (stopping.load(std::memory_order_acquire)) return -2;
            pollfd p{fd, POLLIN, 0};
            const int r = ::poll(&p, 1, timeout_ms);
            if (r < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            if (r == 0) return -2;  // 调用方决定是超时还是继续（这里当停止信号返回）
            if (p.revents & (POLLERR | POLLNVAL)) return -1;
            if (p.revents & (POLLIN | POLLHUP)) {
                const ssize_t n = ::recv(fd, buf, cap, 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
                    return -1;
                }
                return static_cast<int>(n);
            }
        }
    }

    bool peerClosed(int fd) {
        pollfd p{fd, POLLIN, 0};
        const int r = ::poll(&p, 1, 0);
        if (r < 0) return errno != EINTR;
        if (r == 0) return false;
        if (p.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
        if (p.revents & POLLIN) {
            char c = 0;
            const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK);
            if (n == 0) return true;
            if (n < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return false;
                return true;
            }
            return false;  // 客户端发了多余数据，不算断开
        }
        return false;
    }

    // 读一个完整请求。返回：0 成功；>0 要回的错误 HTTP 状态（*ecode/*emsg 已填）；
    // -1 连接中断/停止（不回响应）。
    int readRequest(int fd, HttpRequest* out, std::string* ecode, std::string* emsg) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        std::string buf;
        char tmp[4096];
        std::size_t header_end = std::string::npos;
        for (;;) {
            header_end = buf.find("\r\n\r\n");
            if (header_end != std::string::npos) break;
            if (buf.size() > config.max_header_bytes) {
                *ecode = "header_too_large";
                *emsg = "request header exceeds limit";
                return 431;
            }
            if (std::chrono::steady_clock::now() > deadline) return -1;
            const int n = readSome(fd, tmp, sizeof(tmp), 50);
            if (n == -2) {
                if (stopping.load(std::memory_order_acquire)) return -1;
                continue;  // poll 超时，回到循环检查 deadline
            }
            if (n <= 0) return -1;
            buf.append(tmp, static_cast<std::size_t>(n));
            if (buf.size() > config.max_header_bytes + config.max_body_bytes + 64) {
                *ecode = "header_too_large";
                *emsg = "request header exceeds limit";
                return 431;
            }
        }
        if (header_end + 4 > config.max_header_bytes) {
            *ecode = "header_too_large";
            *emsg = "request header exceeds limit";
            return 431;
        }
        // 请求行
        const std::size_t line_end = buf.find("\r\n");
        const std::string request_line = buf.substr(0, line_end);
        const std::size_t sp1 = request_line.find(' ');
        const std::size_t sp2 = sp1 == std::string::npos ? std::string::npos
                                                          : request_line.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos ||
            request_line.find(' ', sp2 + 1) != std::string::npos) {
            *ecode = "invalid_request";
            *emsg = "malformed request line";
            return 400;
        }
        out->method = request_line.substr(0, sp1);
        out->target = request_line.substr(sp1 + 1, sp2 - sp1 - 1);
        out->version = request_line.substr(sp2 + 1);
        if (out->method.empty() || out->target.empty()) {
            *ecode = "invalid_request";
            *emsg = "malformed request line";
            return 400;
        }
        if (out->version != "HTTP/1.1") {
            *ecode = "http_version_not_supported";
            *emsg = "only HTTP/1.1 is supported";
            return 505;
        }
        if (out->target[0] != '/') {
            *ecode = "invalid_request";
            *emsg = "request target must be origin-form";
            return 400;
        }
        const std::size_t qmark = out->target.find('?');
        out->path = qmark == std::string::npos ? out->target : out->target.substr(0, qmark);

        // 头
        std::size_t pos = line_end + 2;
        bool haveLength = false;
        std::uint64_t contentLength = 0;
        while (pos < header_end) {
            const std::size_t eol = buf.find("\r\n", pos);
            if (eol == std::string::npos || eol > header_end) break;
            const std::string line = buf.substr(pos, eol - pos);
            pos = eol + 2;
            if (line.empty()) continue;
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos || colon == 0) {
                *ecode = "invalid_request";
                *emsg = "malformed header line";
                return 400;
            }
            std::string name = line.substr(0, colon);
            for (char c : name) {
                const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                (c >= '0' && c <= '9') || c == '-' || c == '_';
                if (!ok) {
                    *ecode = "invalid_request";
                    *emsg = "invalid header name";
                    return 400;
                }
            }
            name = toLower(name);
            const std::string value = trim(line.substr(colon + 1));
            if (name == "transfer-encoding") {
                *ecode = "unsupported_transfer_encoding";
                *emsg = "Transfer-Encoding is not supported (use Content-Length)";
                return 400;
            }
            if (name == "content-length") {
                if (haveLength) {
                    *ecode = "invalid_request";
                    *emsg = "duplicate Content-Length";
                    return 400;
                }
                std::uint64_t v = 0;
                if (!parseUint(value, &v)) {
                    *ecode = "invalid_request";
                    *emsg = "invalid Content-Length";
                    return 400;
                }
                haveLength = true;
                contentLength = v;
            }
            out->headers.emplace_back(name, value);
        }
        if (contentLength > config.max_body_bytes) {
            *ecode = "payload_too_large";
            *emsg = "request body exceeds limit (" + std::to_string(config.max_body_bytes) +
                    " bytes)";
            return 413;
        }
        // body
        std::string body = buf.substr(header_end + 4);
        while (body.size() < contentLength) {
            if (std::chrono::steady_clock::now() > deadline) return -1;
            const int n = readSome(fd, tmp, sizeof(tmp), 50);
            if (n == -2) {
                if (stopping.load(std::memory_order_acquire)) return -1;
                continue;
            }
            if (n <= 0) return -1;
            body.append(tmp, static_cast<std::size_t>(n));
        }
        body.resize(static_cast<std::size_t>(contentLength));
        out->body = std::move(body);
        return 0;
    }

    // ---- 线程循环 ----

    void acceptLoop() {
        while (!stopping.load(std::memory_order_acquire)) {
            pollfd p{listen_fd, POLLIN, 0};
            const int r = ::poll(&p, 1, 100);
            if (r < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (r == 0) continue;
            if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
            if (!(p.revents & POLLIN)) continue;
            sockaddr_in sa{};
            socklen_t sl = sizeof(sa);
            const int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&sa), &sl);
            if (cfd < 0) {
                if (errno == EINTR || errno == ECONNABORTED) continue;
                if (stopping.load(std::memory_order_acquire)) break;
                continue;
            }
            // 安全边界：只接受 IPv4 loopback 源地址（监听本身绑定 127.0.0.1）。
            if (sa.sin_family != AF_INET || (ntohl(sa.sin_addr.s_addr) >> 24) != 127) {
                ::close(cfd);
                continue;
            }
            int one = 1;
#ifdef SO_NOSIGPIPE
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            timeval tv{5, 0};
            ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
            ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
            {
                std::lock_guard<std::mutex> lk(fd_mu);
                open_fds.push_back(cfd);
            }
            {
                std::lock_guard<std::mutex> lk(conn_mu);
                if (stopping.load(std::memory_order_acquire)) {
                    ::close(cfd);
                    break;
                }
                conn_queue.push_back(cfd);
            }
            conn_cv.notify_one();
        }
    }

    void workerLoop() {
        for (;;) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lk(conn_mu);
                conn_cv.wait(lk, [&] {
                    return !conn_queue.empty() || stopping.load(std::memory_order_acquire);
                });
                if (conn_queue.empty()) {
                    if (stopping.load(std::memory_order_acquire)) return;
                    continue;
                }
                fd = conn_queue.front();
                conn_queue.pop_front();
            }
            if (fd < 0) {
                ::close(fd);
                return;
            }
            serveConn(fd);
            {
                std::lock_guard<std::mutex> lk(fd_mu);
                open_fds.erase(std::remove(open_fds.begin(), open_fds.end(), fd), open_fds.end());
                ::close(fd);
            }
        }
    }

    // 调度线程：J05 请求队列 → submit → step 循环 → 发布/回收。
    void schedulerLoop() {
        for (;;) {
            // J06：调试压力注入（在调度线程执行 apply_pressure，保持 J03 evictor 单写者）。
            if (dbg_pressure_pending.load(std::memory_order_acquire)) {
                std::uint64_t live = 0;
                std::uint64_t quota = 0;
                {
                    std::lock_guard<std::mutex> dl(dbg_mu);
                    live = dbg_pressure_live;
                    quota = dbg_pressure_quota;
                }
                engine::Qwen4expPressureResult r;
                if (prefix_evictor != nullptr) r = prefix_evictor->apply_pressure(live, quota);
                {
                    std::lock_guard<std::mutex> dl(dbg_mu);
                    dbg_pressure_result = r;
                }
                syncPrefixStats();
                dbg_pressure_pending.store(false, std::memory_order_release);
                dbg_pressure_done.store(true, std::memory_order_release);
                dbg_cv.notify_all();
            }
            std::vector<ReqPtr> incoming;
            bool stop = false;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait(lk, [&] {
                    return !pending.empty() || sched_stop ||
                           dbg_pressure_pending.load(std::memory_order_acquire);
                });
                stop = sched_stop;
                while (!pending.empty()) {
                    incoming.push_back(pending.front());
                    pending.pop_front();
                }
            }
            if (stop) {
                // 关停：未提交的请求直接取消（不开会话）；活动 job 取消并在块边界收尾。
                for (auto& req : incoming) finishNoSession(req, ReqState::Cancelled, "cancelled",
                                                           true, std::string(), std::string());
                for (auto& a : active) sched.request_cancel(a.job);
                while (!active.empty()) {
                    const bool s = sched.step();
                    publishAndFinalize();
                    if (!s && !active.empty()) {
                        // 不应发生（step() 返回 false 表示就绪队列空 → 所有 active 应已
                        // 终态并被 publishAndFinalize 移出）。防御：若调度器不变量被
                        // 破坏，残留 active 的 job 已不在就绪队列、不会再被调度器跑块；
                        // 这里强制按 failed 收尾并 prune→release 会话，绝不泄漏会话缓冲。
                        for (const Active& a : active) {
                            if (a.pinned_checkpoint != 0 && prefix_evictor != nullptr) {
                                prefix_evictor->unpin_checkpoint(a.pinned_checkpoint);
                            }
                            sched.prune(a.job);
                            engine::release_qwen4exp_session(pool, a.session);
                            delete a.session;
                            jobs_completed.fetch_add(1, std::memory_order_relaxed);
                            RequestSnapshot snap;
                            {
                                std::lock_guard<std::mutex> lk(a.req->m);
                                a.req->state = ReqState::Failed;
                                a.req->finish_reason = "error";
                                a.req->cancelled = false;
                                a.req->error_code = "shutdown_drain_stuck";
                                a.req->error_message = "shutdown drain left an active job";
                                snap = snapshotLocked(*a.req);
                                a.req->cv.notify_all();
                            }
                            completedRecord(a.req, snap);
                        }
                        active.clear();
                        active_count.store(0, std::memory_order_release);
                        break;
                    }
                }
                break;
            }
            for (std::size_t i = 0; i < incoming.size(); ++i) {
                if (active.size() >= config.max_concurrent) {
                    std::lock_guard<std::mutex> lk(q_mu);
                    for (std::size_t k = incoming.size(); k > i; --k) {
                        pending.push_front(incoming[k - 1]);
                    }
                    break;
                }
                ReqPtr req = incoming[i];
                bool cr = false;
                {
                    std::lock_guard<std::mutex> lk(req->m);
                    cr = req->cancel_requested;
                }
                if (cr) {
                    finishNoSession(req, ReqState::Cancelled, "cancelled", true, std::string(),
                                    std::string());
                    continue;
                }
                // VG01 守卫准入核（serve 全入口接线·建 job 前）。env QWEN4EXP_GUARD
                // 默认 0 = 关：guardOn() 返 false 时本段不执行，startReq 行为逐位不变
                // （off 默认路径）。开态下在 startReq 建 job 前核「本请求并发总预留 ≤
                // 限额 L」；超限先走压力动作（真驱/缩批由 serve 既有 prefix_evictor 做），
                // 仍不足即拒收（finishNoSession 报 guard_over_budget，不建 job、不入队）。
                if (guardOn()) {
                    std::uint64_t seeded = 0;
                    if (!req->prefix_domain.empty()) seeded = req->prefix_seeded_tokens;
                    std::string gcode, gmsg;
                    if (!guardAdmitPrecheck(req, static_cast<std::uint32_t>(req->prompt_ids.size()),
                                            static_cast<std::uint32_t>(seeded), &gcode, &gmsg)) {
                        finishNoSession(req, ReqState::Failed, "error", false, gcode, gmsg);
                        continue;
                    }
                }
                startReq(req);
            }
            while (!active.empty()) {
                const bool s = sched.step();
                publishAndFinalize();
                if (!s) break;
                // 新请求到达或关停请求 → 回到外层（先提交新请求再继续跑块），保证块粒度
                // 交替：不会把一个会话一口气跑到完才看见刚入队的另一个会话。
                bool wake = false;
                {
                    std::lock_guard<std::mutex> lk(q_mu);
                    wake = !pending.empty() || sched_stop;
                }
                if (wake) break;
            }
        }
    }

    engine::Qwen4expPrefixFingerprint prefixFingerprint(const std::string& domain) const {
        engine::Qwen4expPrefixFingerprint fp;
        fp.domain = domain;
        fp.model = config.prefix_model;
        fp.templ = config.prefix_templ;
        fp.precision = 0;
        return fp;
    }

    // J-wire：登记检查点（调度线程；会话每到达一个 64 对齐位置尝试一次）。
    // 时机：预填完成后的块（首个可见输出对应的块；总 prompt 长为 64 倍数时即预填末块）——
    // 分块预填下中间块到达 64 边界同样登记（J06 长共享前缀 + 后缀要能在前缀边界挂检查点）；
    // decode 跨过 64 边界也登记（序列前缀同样可复用）。每会话每个位置只尝试一次；
    // 登记是尽力而为：CapacityExceeded（J02 上限 / J03 压力第 3 级）语义 = 本次不登记、
    // 非错误；其它失败同样不影响请求结果（前缀只是加速缓存）。
    void maybeRegisterPrefixCheckpoint(Active& a) {
        if (!a.prefix_armed || prefix_evictor == nullptr || prefix_index == nullptr) return;
        const engine::Qwen4expSession* s = a.session;
        const std::uint32_t pos = s->position;
        if (pos < engine::kQwen4expPrefixBlockTokens) return;
        if ((pos % engine::kQwen4expPrefixBlockTokens) != 0u) return;
        if (pos == a.last_registered_position) return;
        if (pos != s->tokens_seen.size()) return;  // J02 前置：position == tokens_seen.size()
        if (!s->paged) return;                     // J02 前置：检查点只支持分页会话
        a.last_registered_position = pos;
        std::uint64_t id = 0;
        const engine::HybridStatus st = prefix_evictor->register_checkpoint(
            plan, *s, prefixFingerprint(a.req->prefix_domain), &id, "jwire.serve");
        if (st.ok()) {
            pf_registrations.fetch_add(1, std::memory_order_relaxed);
        } else if (st.code == engine::HybridCode::CapacityExceeded) {
            pf_register_rejected.fetch_add(1, std::memory_order_relaxed);
        }
        syncPrefixStats();
    }

    // VG01 守卫入参（env QWEN4EXP_GUARD_M_AVAIL / _H / _B_CAP，十进制字节 int64）。
    // 与 engine::qwen4exp_scheduler::guardEnvLL 同口径（未设/空/解析失败 → def）。仅
    // 开态守卫读，off 路径不读。
    static long long guardBudgetLL(const char* name, long long def) {
        if (const char* env = std::getenv(name)) {
            if (env[0] == '\0') return def;
            try {
                std::size_t idx = 0;
                long long v = std::stoll(env, &idx);
                if (idx == std::char_traits<char>::length(env)) return v;
            } catch (...) {
                return def;
            }
        }
        return def;
    }

    // VG01 守卫观测快照（任意线程读；原子镜像）。供库内与测试读取核对；未接 HTTP 路由
    // （serve 无 /debug/guard handler）。
    struct GuardStats {
        bool enabled = false;
        std::uint64_t admit_calls = 0;
        std::uint64_t admit_rejected = 0;
        std::uint64_t pressure_calls = 0;
        std::uint64_t pressure_evicted = 0;
        std::uint64_t pressure_shrunk = 0;
        std::uint64_t pressure_paused = 0;
        std::uint64_t pressure_terminated = 0;
        std::uint64_t sample_calls = 0;
        std::uint64_t sample_drift = 0;
    };
    GuardStats guardStatsSnapshot() const {
        GuardStats s;
        s.enabled = guardOn();
        s.admit_calls = guard_admit_calls.load(std::memory_order_relaxed);
        s.admit_rejected = guard_admit_rejected.load(std::memory_order_relaxed);
        s.pressure_calls = guard_pressure_calls.load(std::memory_order_relaxed);
        s.pressure_evicted = guard_pressure_evicted.load(std::memory_order_relaxed);
        s.pressure_shrunk = guard_pressure_shrunk.load(std::memory_order_relaxed);
        s.pressure_paused = guard_pressure_paused.load(std::memory_order_relaxed);
        s.pressure_terminated = guard_pressure_terminated.load(std::memory_order_relaxed);
        s.sample_calls = guard_sample_calls.load(std::memory_order_relaxed);
        s.sample_drift = guard_sample_drift.load(std::memory_order_relaxed);
        return s;
    }

    // VG01 守卫开（env QWEN4EXP_GUARD 默认 0 = 关）。每次调度循环读一次（与 scheduler
    // submit 同口径：未设/空/"0"/"false"/"off" → 关；"1"/"true"/"on" → 开；其它非法值
    // 视为关——非法值由 scheduler submit 的 admit 路径以 invalidArg 拒收，此处 off
    // 即零行为变化）。off 时所有守卫路径不执行 → serve 逐位不变。
    bool guardOn() const {
        bool on = false;
        engine::guardEnabledFromEnv(&on);
        return on;
    }

    // VG01 守卫准入核（serve 全入口接线·调度循环准入侧）。在 startReq 建 job 前调用：
    // 把本请求的「并发总预留」保守上界（执行器块 logits 缓冲 + 会话私有状态占比，只读
    // 引用 plan/会话字节口径，不另记一份账，与 scheduler submit 同口径）交守卫核「总预留
    // ≤ 限额 L」。超限先按 pressureCheck 走压力动作（evict_fn/shrink_fn 指向 serve 真实
    // prefix_evictor->apply_pressure 驱逐 / 缩批，不另造机制）；仍不足即拒收（不建 job、
    // 不入队，不杀进程、不强收在途）。返回 ok=可继续 startReq；!ok=已 finishNoSession，
    // 调用方不得再 startReq。守卫是「编排 + 断言」，真驱/缩批由 serve 既有 prefix_evictor
    // 做。仅守卫开（guardOn()）时调用本方法。
    bool guardAdmitPrecheck(const ReqPtr& req, std::uint32_t prompt_tokens,
                            std::uint32_t seeded, std::string* err_code,
                            std::string* err_msg) {
        (void)req;  // 预留：后续按请求细化分项（当前用 prompt_tokens/seeded 保守上界）
        const std::uint32_t effectiveTokens =
            prompt_tokens > seeded ? prompt_tokens - seeded : prompt_tokens;
        // 执行器块容量（与 scheduler submit 同口径：无预填分块 → 整段一块 = effectiveTokens）。
        const std::uint64_t vocab = static_cast<std::uint64_t>(plan.hparams().n_vocab);
        const std::uint64_t tPeak = static_cast<std::uint64_t>(effectiveTokens) * vocab * 4u;
        // 会话私有状态占比（position/max_ctx × 权重字节；新会话 position=seeded）。
        std::uint64_t sState = 0;
        {
            const std::uint64_t weightBytes = static_cast<std::uint64_t>(weights.total_weight_bytes);
            const std::uint64_t pos = static_cast<std::uint64_t>(seeded);
            const std::uint64_t maxCtx = static_cast<std::uint64_t>(config.max_ctx);
            if (maxCtx > 0) {
                sState = pos >= maxCtx ? weightBytes : (weightBytes * pos) / maxCtx;
            }
        }
        // 限额 L = min(M_avail − H, B_cap)（VB02 口径；env 给，缺省保守默认）。
        const long long mAvail = guardBudgetLL("QWEN4EXP_GUARD_M_AVAIL", /*def=*/(1ll << 40));
        const long long hBytes = guardBudgetLL("QWEN4EXP_GUARD_H", /*def=*/0);
        // 命令行 --overmem-budget 给出时作为预算上限参与 B_cap：与 env 上限取更严者
        // （两个上限都须满足）；未给（-1）→ 只用 env，行为与现状逐位一致。
        const long long envBCap = guardBudgetLL("QWEN4EXP_GUARD_B_CAP", /*def=*/(1ll << 40));
        const long long cliBudget = engine::overmem_cli_budget();
        const long long bCap =
            (cliBudget >= 0 && cliBudget < envBCap) ? cliBudget : envBCap;
        const bool memAvail = mAvail > 0;
        engine::MemoryGuard guard(mAvail, hBytes, bCap, memAvail);
        engine::GuardBreakdown bd{};
        bd.t_peak = tPeak;
        bd.s_state = sState;
        guard_admit_calls.fetch_add(1, std::memory_order_relaxed);
        engine::GuardDecision d = guard.admit(bd);
        if (d.ok()) {
            // 准入通过：在限内。仍做一次失效采样核对（读真实池在途槽位），供 on 态
            // 可观察证据（守卫被构造、admit 被调、sample 被调）。采样只读引用本 guard
            // 的追踪器（admit 已登记快照）+ 真实 BufferPool 在途，不另记一份字节账。
            guardSampleObserve(guard.tracker());
            return true;
        }
        // 超限：压力动作（真驱/缩批由 serve 既有 prefix_evictor 做，回调指向 apply_pressure）。
        guard_pressure_calls.fetch_add(1, std::memory_order_relaxed);
        engine::GuardDecision p = guard.pressureCheck(
            bd, /*evictable_bytes=*/0, /*shrinkable_bytes=*/0,
            [this]() -> std::uint64_t {
                // 去无引用副本：调 serve 真实 evictor 的 apply_pressure（驱逐无引用
                // 检查点）。无 evictor（前缀未启用）→ 0（守卫只记账，不另造驱逐）。
                if (prefix_evictor == nullptr) return 0;
                const rt::BufferStats bs = pool.stats();
                const engine::Qwen4expPressureResult r =
                    prefix_evictor->apply_pressure(bs.liveBytes, bs.idleBytes);
                return static_cast<std::uint64_t>(r.level1_evicted + r.level2_evicted);
            },
            nullptr);
        if (p.has_pressure) {
            if (p.code == engine::GuardCode::PressureEvicted)
                guard_pressure_evicted.fetch_add(1, std::memory_order_relaxed);
            else if (p.code == engine::GuardCode::PressureShrunk)
                guard_pressure_shrunk.fetch_add(1, std::memory_order_relaxed);
            else if (p.code == engine::GuardCode::PressurePaused)
                guard_pressure_paused.fetch_add(1, std::memory_order_relaxed);
            else if (p.terminated())
                guard_pressure_terminated.fetch_add(1, std::memory_order_relaxed);
        }
        // 压力动作后仍不足 / 限额算不出 / 终止 → 拒收（不建 job、不入队）。
        guard_admit_rejected.fetch_add(1, std::memory_order_relaxed);
        if (err_code != nullptr) *err_code = "guard_over_budget";
        if (err_msg != nullptr) {
            *err_msg = "VG01 预算守卫拒收（超支不继续）: " + d.detail + " | pressure: " + p.detail;
        }
        return false;
    }

    // VG01 失效采样核对（serve 全入口接线·调度循环）。tracker 为本次 guard 的追踪器
    // （admit 已登记快照）。只读引用真实 BufferPool 在途槽位口径构造 GuardSlotStats，
    // 交守卫聚合核对（count + inflight）。漂移即计数（不杀进程、不中止请求——守卫是
    // 「编排 + 断言」，失效只上报）。仅守卫开时调用。
    void guardSampleObserve(engine::GuardBreakdownTracker& tracker) {
        guard_sample_calls.fetch_add(1, std::memory_order_relaxed);
        const rt::BufferStats bs = pool.stats();
        engine::GuardSlotStats stats;
        stats.slot_count = bs.liveCount + bs.idleCount;
        stats.live_slots = bs.liveCount;
        stats.live_bytes = bs.liveBytes;
        stats.idle_slots = bs.idleCount;
        stats.idle_bytes = bs.idleBytes;
        stats.inflight_slots = bs.inFlightCount;
        stats.inflight_bytes = bs.inFlightBytes;
        stats.alloc_count = bs.allocCount;
        stats.free_count = bs.freeCount;
        stats.reuse_hits = bs.reuseHits;
        stats.evict_count = 0;  // 池侧无 evict_count 口径（evictor 侧另算）；只读引用，不另记
        stats.pin_slots = bs.liveCount;  // 占用（pin>0）或在途 ≈ liveCount（VA 口径）
        stats.pinned_bytes = bs.liveBytes;
        engine::FailureSampler sampler(&tracker);
        bool ok = false;
        std::string detail;
        guardSampleCheck(sampler, stats, &ok, &detail);
        if (!ok) guard_sample_drift.fetch_add(1, std::memory_order_relaxed);
    }

    void startReq(const ReqPtr& req) {
        auto* session = new engine::Qwen4expSession();
        const std::uint32_t total = static_cast<std::uint32_t>(req->prompt_ids.size());
        const bool prefixUsed = prefix_evictor != nullptr && !req->prefix_domain.empty();
        std::uint32_t seeded = 0;
        std::string outcomeStr;
        std::string lookupStr;
        std::uint64_t hitCheckpoint = 0;
        std::uint64_t pinned = 0;
        engine::HybridStatus st;
        if (prefixUsed) {
            if (config.prefix_model.empty() || config.prefix_templ.empty()) {
                delete session;
                finishNoSession(req, ReqState::Failed, "error", false, "prefix_not_configured",
                                "prefix enabled but prefix_model/prefix_templ is empty");
                return;
            }
            engine::Qwen4expEvictor::OpenResult pres;
            if (total >= 2) {
                // 可续起前缀必须严格短于 prompt：L ≤ P−1（至少剩 1 个 token，续算才能
                // 产出 logits；L == P 的检查点无法直接生成下一 token）→ 以 P−1 个 token 查表。
                st = prefix_evictor->open_session_with_prefix(
                    pool, plan, prefixFingerprint(req->prefix_domain), req->prompt_ids.data(),
                    total - 1, config.max_ctx, *session, &pres, "jwire.serve");
            } else {
                st = engine::open_qwen4exp_session(pool, plan, config.max_ctx, *session);
                if (st.ok()) {
                    pres.outcome = engine::Qwen4expRequestOutcome::ComputedNew;
                    pres.prefix.lookup.outcome = engine::Qwen4expPrefixOutcome::NoMatch;
                }
            }
            if (st.ok()) {
                outcomeStr = prefixOutcomeName(pres.outcome);
                lookupStr = prefixLookupName(pres.prefix.lookup.outcome);
                seeded = pres.prefix.seeded_tokens;
                hitCheckpoint = pres.prefix.lookup.checkpoint_id;
                if (pres.pinned) pinned = pres.pinned_checkpoint_id;
                if (pres.prefix.lookup.outcome == engine::Qwen4expPrefixOutcome::Disabled) {
                    outcomeStr = "disabled";  // env QWEN4EXP_PREFIX 关：不续起、不登记
                    lookupStr = "disabled";
                }
            }
        } else {
            st = engine::open_qwen4exp_session(pool, plan, config.max_ctx, *session);
        }
        if (!st.ok()) {
            delete session;
            finishNoSession(req, ReqState::Failed, "error", false, "session_open_failed",
                            st.message);
            return;
        }
        // 批1 接线：load 期建好的槽位池转共享挂进会话（多请求共享：复制 shared_ptr
        // 引用，首会话结束不析构池）。
        engine::qwen4exp_session_attach_slot_pools_shared(*session, shared_slot_pools);
        // 批1 接线：execute 期会话预算复核用 load 期反算 N（上界）与限额。
        if (session_budget != nullptr) session->slot_budget = *session_budget;

        // 批1 接线：execute 期会话预算复核（未知①）。用真实 S_state（open 期实际分配）
        // 复核 load 期反算 N；不满足 → 准入拒绝（CapacityExceeded，带 B_min/缺额）。
        // 会话未带预算（守卫关回落 top_k 等分）→ 通过（逐位不变）。
        {
            engine::Qwen4expSessionBudgetInput binput;
            binput.limit_bytes = session->slot_budget.limit_bytes;  // 守卫口径 L（load 期已存）
            binput.w_fix = session->slot_budget.w_fix;  // §6.1 常驻固定权重（load 期 plan 现算）
            binput.s_state = static_cast<std::int64_t>(session->state_bytes);
            // 批4：同步按需读路径在途读计入 R_inflight；槽位分派阶段为 0（§6.1）。
            binput.r_inflight = engine::qwen4exp_overmem_r_inflight(
                weights, !session->slot_pools.empty());
            st = engine::qwen4exp_session_slot_budget_recheck(*session, binput, "jwire.serve");
            if (!st.ok()) {
                engine::release_qwen4exp_session(pool, session);
                delete session;
                finishNoSession(req, ReqState::Failed, "error", false,
                                "session_slot_budget_recheck_failed", st.message);
                return;
            }
        }
        engine::Qwen4expSchedJobId job = engine::kQwen4expSchedInvalidJob;
        // 续起会话（position = L）：只把剩余 prompt [L, P) 交给调度器（J-int：submit 接受 position>0）。
        st = sched.submit(*session, req->prompt_ids.data() + seeded, total - seeded, config.eos_id,
                          req->max_tokens, false, &job);
        if (!st.ok()) {
            if (pinned != 0 && prefix_evictor != nullptr) {
                prefix_evictor->unpin_checkpoint(pinned);
            }
            engine::release_qwen4exp_session(pool, session);
            delete session;
            finishNoSession(req, ReqState::Failed, "error", false, "submit_failed", st.message);
            return;
        }
        bool cancelNow = false;
        {
            std::lock_guard<std::mutex> lk(req->m);
            req->job_id = job;
            req->state = ReqState::Running;
            req->prompt_tokens = total;
            req->prefix_outcome = outcomeStr;
            req->prefix_lookup = lookupStr;
            req->prefix_seeded_tokens = seeded;
            req->prefix_checkpoint_id = hitCheckpoint;
            cancelNow = req->cancel_requested;
            if (rt::qprof::enabled() && req->prof_req != 0) {
                req->prof_queue_ns = rt::qprof::nowNs() - req->prof_arrival;
                rt::qprof::noteRequestQueued(req->prof_req, req->prof_queue_ns);
                const char* cstate = seeded > 0 ? "prefix_hit"
                                                : (outcomeStr == "computed_new" ? "prefix_miss"
                                                                                : "cold");
                rt::qprof::noteCacheState(req->prof_req, cstate, seeded);
                sched.setProfileReq(job, req->prof_req);
            }
        }
        if (cancelNow) sched.request_cancel(job);  // 竞态：取消先于 job_id 可见
        Active act;
        act.req = req;
        act.session = session;
        act.job = job;
        act.prefix_armed = prefixUsed && outcomeStr != "disabled";
        act.pinned_checkpoint = pinned;
        // J06：续起会话的起点 L 本身就是检查点位置——记入 last_registered_position，
        // 避免并发轮里「尚未跑第一块」的续起会话在别的会话块后被重复登记（同位置替换 =
        // 白拷一次 63 MiB 快照，且使 registrations/checkpoint_id 随调度次序漂移）。
        act.last_registered_position = seeded;
        active.push_back(act);
        active_count.store(static_cast<std::uint32_t>(active.size()), std::memory_order_release);
        jobs_submitted.fetch_add(1, std::memory_order_relaxed);
        if (prefixUsed) syncPrefixStats();
    }

    void publishTokens(const Active& a) {
        const engine::Qwen4expGenerateResult* res = sched.job_result(a.job);
        if (res == nullptr) return;
        std::size_t have = 0;
        {
            std::lock_guard<std::mutex> lk(a.req->m);
            have = a.req->tokens.size();
        }
        if (res->tokens.size() <= have) return;
        std::vector<std::int32_t> newToks(res->tokens.begin() +
                                              static_cast<std::ptrdiff_t>(have),
                                          res->tokens.end());
        std::vector<std::string> decoded;
        decoded.reserve(newToks.size());
        for (std::int32_t tok : newToks) {
            std::string bytes;
            std::string derr;
            {
                std::lock_guard<std::mutex> tl(tok_mu);
                if (hooks.decode) hooks.decode(tok, &bytes, &derr);
            }
            decoded.push_back(std::move(bytes));
        }
        std::lock_guard<std::mutex> lk(a.req->m);
        for (std::size_t i = 0; i < newToks.size(); ++i) {
            a.req->tokens.push_back(newToks[i]);
            a.req->token_bytes.push_back(decoded[i]);
        }
        a.req->cv.notify_all();
    }

    void publishAndFinalize() {
        captureBlockLog();
        for (std::size_t i = 0; i < active.size();) {
            Active a = active[i];
            publishTokens(a);
            // J-wire：块后登记检查点（先于 finalize——预填块即终态时也要能登记）。
            maybeRegisterPrefixCheckpoint(a);
            engine::Qwen4expSchedState st = engine::Qwen4expSchedState::Queued;
            const bool have = sched.job_state(a.job, &st);
            if (!have || st != engine::Qwen4expSchedState::Queued) {
                finalizeTerminal(a, st);
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(i));
                active_count.store(static_cast<std::uint32_t>(active.size()),
                                   std::memory_order_release);
            } else {
                active[i].last_registered_position = a.last_registered_position;
                ++i;
            }
        }
    }

    // 块日志快照：只在调度线程读 sched.block_log()（其 vector 扩容期间并发读是 UB），
    // 新增条目追加进 block_log_snapshot（mutex 保护），供测试/观测线程读取。
    std::size_t log_copied = 0;
    void captureBlockLog() {
        const auto& log = sched.block_log();
        if (log.size() <= log_copied) return;
        std::lock_guard<std::mutex> lk(log_mu);
        for (std::size_t i = log_copied; i < log.size(); ++i) {
            BlockLogEntry e;
            e.job = static_cast<std::uint32_t>(log[i].job);
            e.kind = static_cast<int>(log[i].kind);
            e.tokens = log[i].tokens;
            e.first_block = log[i].first_block;
            e.wait_blocks = log[i].wait_blocks;
            e.start_ns = log[i].start_ns;
            e.elapsed_ns = log[i].elapsed_ns;
            // job → request_id：captureBlockLog 在 finalizeTerminal 之前调用，active 仍含该 job。
            for (const Active& a : active) {
                if (a.job == log[i].job) {
                    e.request_id = a.req->id;
                    break;
                }
            }
            block_log_snapshot.push_back(std::move(e));
        }
        log_copied = log.size();
    }

    void finishNoSession(const ReqPtr& req, ReqState state, const std::string& finish,
                         bool cancelled, const std::string& ecode, const std::string& emsg) {
        RequestSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(req->m);
            req->state = state;
            req->finish_reason = finish;
            req->cancelled = cancelled;
            req->error_code = ecode;
            req->error_message = emsg;
            snap = snapshotLocked(*req);
            req->cv.notify_all();
        }
        if (rt::qprof::enabled() && req->prof_req != 0) {
            rt::qprof::noteRequestEnd(req->prof_req, finish.c_str(), snap.token_ids.size(),
                                      rt::qprof::nowNs() - req->prof_arrival, 0, 0,
                                      req->prof_queue_ns);
        }
        completedRecord(req, snap);
    }

    // 终态收尾（调度线程）：prune(job) → release 会话（J04 §11 N2 结束顺序）。
    void finalizeTerminal(const Active& a, engine::Qwen4expSchedState st) {
        const ReqPtr& req = a.req;
        std::string finish = "length";
        bool cancelled = false;
        std::string ecode;
        std::string emsg;
        if (st == engine::Qwen4expSchedState::Done) {
            const engine::Qwen4expGenerateResult* res = sched.job_result(a.job);
            finish = res != nullptr ? res->finish_reason : "length";
        } else if (st == engine::Qwen4expSchedState::Cancelled) {
            finish = "cancelled";
            cancelled = true;
        } else {
            finish = "error";
            ecode = "generation_failed";
            const engine::HybridStatus* js = sched.job_status(a.job);
            emsg = js != nullptr ? js->message : "generation job failed";
        }
        std::uint64_t blocks = 0;
        sched.job_blocks_run(a.job, &blocks);
        const std::uint32_t pos = a.session->position;
        const std::uint64_t seen = a.session->tokens_seen.size();
        // 结束顺序：J03 解 pin（会话引用释放，检查点留给 LRU 驱逐）→ prune(job)（归还块
        // 执行器 Scratch）→ release 会话（全部状态缓冲归池）。
        if (a.pinned_checkpoint != 0 && prefix_evictor != nullptr) {
            prefix_evictor->unpin_checkpoint(a.pinned_checkpoint);
        }
        sched.prune(a.job);
        engine::release_qwen4exp_session(pool, a.session);
        delete a.session;
        jobs_completed.fetch_add(1, std::memory_order_relaxed);
        RequestSnapshot snap;
        {
            std::lock_guard<std::mutex> lk(req->m);
            ReqState finalState = st == engine::Qwen4expSchedState::Done
                                      ? ReqState::Done
                                      : (st == engine::Qwen4expSchedState::Cancelled
                                             ? ReqState::Cancelled
                                             : ReqState::Failed);
            // 找茬 N3：取消与「job 正常完成」竞态时以取消为准——只要取消确认
            // （cancel_requested 置位）发生在终态写入之前，终态一律 cancelled，
            // 保证「取消确认 cancelled:true」与 SSE/JSON 终态口径一致（已输出保留、
            // 不再输出）。执行失败仍报 error（不被取消掩盖）。
            if (req->cancel_requested && finalState == ReqState::Done) {
                finalState = ReqState::Cancelled;
                finish = "cancelled";
                cancelled = true;
            }
            req->state = finalState;
            req->finish_reason = finish;
            req->cancelled = cancelled;
            req->blocks_run = blocks;
            req->session_position = pos;
            req->tokens_seen = seen;
            req->error_code = ecode;
            req->error_message = emsg;
            snap = snapshotLocked(*req);
            req->cv.notify_all();
        }
        if (rt::qprof::enabled() && req->prof_req != 0) {
            rt::qprof::noteRequestEnd(req->prof_req, finish.c_str(), snap.token_ids.size(),
                                      rt::qprof::nowNs() - req->prof_arrival, 0, 0,
                                      req->prof_queue_ns);
        }
        completedRecord(req, snap);
    }

    void completedRecord(const ReqPtr& req, const RequestSnapshot& snap) {
        std::lock_guard<std::mutex> lk(reg_mu);
        if (outstanding_count > 0) --outstanding_count;
        outstanding_atomic.store(outstanding_count, std::memory_order_release);
        completed_order.push_back(DoneEntry{req->id, req->serial});
        completed_snaps[req->id] = SnapEntry{req->serial, snap};
        while (completed_order.size() > kCompletedRetention) {
            const DoneEntry old = completed_order.front();
            completed_order.pop_front();
            auto it = registry.find(old.id);
            if (it != registry.end() && it->second->serial == old.serial) {
                bool term = false;
                {
                    std::lock_guard<std::mutex> rl(it->second->m);
                    term = terminal(it->second->state);
                }
                if (term) registry.erase(it);
            }
            auto sit = completed_snaps.find(old.id);
            if (sit != completed_snaps.end() && sit->second.serial == old.serial) {
                completed_snaps.erase(sit);
            }
        }
    }

    void cancelReq(const ReqPtr& req) {
        engine::Qwen4expSchedJobId job = 0;
        {
            std::lock_guard<std::mutex> lk(req->m);
            req->cancel_requested = true;
            job = req->job_id;
        }
        if (job != engine::kQwen4expSchedInvalidJob) sched.request_cancel(job);
        q_cv.notify_all();  // 若还在 J05 队列里（未提交），唤醒调度线程按取消收尾
    }

    // ---- HTTP 处理 ----

    void serveConn(int fd) {
        HttpRequest req;
        std::string ecode;
        std::string emsg;
        const int st = readRequest(fd, &req, &ecode, &emsg);
        if (st < 0) return;
        if (st > 0) {
            sendError(fd, st, ecode, emsg);
            return;
        }
        route(fd, req);
    }

    void route(int fd, const HttpRequest& req) {
        if (req.path == "/health") {
            if (req.method != "GET") {
                sendError(fd, 405, "method_not_allowed", "use GET /health", "Allow: GET\r\n");
                return;
            }
            handleHealth(fd);
            return;
        }
        if (req.path == "/v1/models") {
            if (req.method != "GET") {
                sendError(fd, 405, "method_not_allowed", "use GET /v1/models", "Allow: GET\r\n");
                return;
            }
            handleModels(fd);
            return;
        }
        if (req.path == "/v1/chat/completions") {
            if (req.method != "POST") {
                sendError(fd, 405, "method_not_allowed", "use POST /v1/chat/completions",
                          "Allow: POST\r\n");
                return;
            }
            handleChat(fd, req);
            return;
        }
        if (req.path == "/v1/cancel") {
            if (req.method != "POST") {
                sendError(fd, 405, "method_not_allowed", "use POST /v1/cancel", "Allow: POST\r\n");
                return;
            }
            handleCancelBody(fd, req);
            return;
        }
        const std::string prefix = "/v1/chat/completions/";
        if (req.path.rfind(prefix, 0) == 0) {
            const std::string id = req.path.substr(prefix.size());
            if (id.empty() || id.find('/') != std::string::npos) {
                sendError(fd, 404, "not_found", "unknown path: " + req.path);
                return;
            }
            if (req.method != "DELETE") {
                sendError(fd, 405, "method_not_allowed", "use DELETE " + req.path,
                          "Allow: DELETE\r\n");
                return;
            }
            handleCancelId(fd, id);
            return;
        }
        // J06：观测/测试钩子（仅 prefix_enabled 时存在；开关关 → 与 J05 相同的 404）。
        if (config.prefix_enabled && req.path == "/debug/blocks") {
            if (req.method != "GET") {
                sendError(fd, 405, "method_not_allowed", "use GET /debug/blocks",
                          "Allow: GET\r\n");
                return;
            }
            handleDebugBlocks(fd);
            return;
        }
        if (config.prefix_enabled && req.path == "/debug/pressure") {
            if (req.method != "POST") {
                sendError(fd, 405, "method_not_allowed", "use POST /debug/pressure",
                          "Allow: POST\r\n");
                return;
            }
            handleDebugPressure(fd, req);
            return;
        }
        sendError(fd, 404, "not_found", "unknown path: " + req.path);
    }

    // J06：块日志 + 池水位 + prefix 计数（GET /debug/blocks；仅 prefix_enabled）。
    void handleDebugBlocks(int fd) {
        std::vector<BlockLogEntry> log;
        {
            std::lock_guard<std::mutex> lk(log_mu);
            log = block_log_snapshot;
        }
        const PrefixStats ps = prefixStatsSnapshot();
        std::string b = "{\"blocks\":[";
        for (std::size_t i = 0; i < log.size(); ++i) {
            if (i != 0) b += ",";
            b += "{\"job\":" + std::to_string(log[i].job) +
                 ",\"request_id\":" + jsonStr(log[i].request_id) +
                 ",\"kind\":" + std::to_string(log[i].kind) +
                 ",\"tokens\":" + std::to_string(log[i].tokens) +
                 ",\"first_block\":" + (log[i].first_block ? "true" : "false") +
                 ",\"wait_blocks\":" + std::to_string(log[i].wait_blocks) +
                 ",\"start_ns\":" + std::to_string(log[i].start_ns) +
                 ",\"elapsed_ns\":" + std::to_string(log[i].elapsed_ns) + "}";
        }
        b += "],\"pool_live_bytes\":" +
             std::to_string(static_cast<std::uint64_t>(pool.stats().liveBytes)) +
             ",\"prefix\":{\"enabled\":" + std::string(ps.enabled ? "true" : "false") +
             ",\"requests\":" + std::to_string(ps.requests) +
             ",\"computed_new\":" + std::to_string(ps.computed_new) +
             ",\"resumed\":" + std::to_string(ps.resumed) +
             ",\"recomputed_after_eviction\":" + std::to_string(ps.recomputed_after_eviction) +
             ",\"seeded_tokens_total\":" + std::to_string(ps.seeded_tokens_total) +
             ",\"registrations\":" + std::to_string(ps.registrations) +
             ",\"register_rejected\":" + std::to_string(ps.register_rejected) +
             ",\"checkpoints\":" + std::to_string(ps.checkpoints) +
             ",\"evictions\":" + std::to_string(ps.evictions) + "}}";
        sendResponse(fd, 200, "application/json; charset=utf-8", b);
    }

    // J06：压力注入（POST /debug/pressure；仅 prefix_enabled）——样本交给调度线程执行
    // J03 apply_pressure（evictor 单写者），HTTP 线程等待结果。
    void handleDebugPressure(int fd, const HttpRequest& req) {
        JVal v;
        std::string err;
        if (!JParser(req.body).parse(&v, &err) || v.type != JVal::Obj) {
            sendError(fd, 400, "invalid_json", "request body must be a JSON object: " + err);
            return;
        }
        for (const auto& kv : v.obj) {
            if (kv.first != "live_bytes" && kv.first != "quota_bytes") {
                sendError(fd, 400, "unsupported_parameter",
                          "field '" + kv.first + "' is not supported");
                return;
            }
        }
        const JVal* lv = v.find("live_bytes");
        const JVal* qv = v.find("quota_bytes");
        if (lv == nullptr || qv == nullptr || lv->type != JVal::Num || qv->type != JVal::Num ||
            !lv->isInt || !qv->isInt || lv->i < 0 || qv->i < 0) {
            sendError(fd, 400, "invalid_request",
                      "live_bytes and quota_bytes (non-negative integers) are required");
            return;
        }
        if (prefix_evictor == nullptr) {
            sendError(fd, 503, "prefix_not_configured", "prefix evictor is not available");
            return;
        }
        {
            std::lock_guard<std::mutex> dl(dbg_mu);
            dbg_pressure_live = static_cast<std::uint64_t>(lv->i);
            dbg_pressure_quota = static_cast<std::uint64_t>(qv->i);
            dbg_pressure_done.store(false, std::memory_order_release);
            dbg_pressure_pending.store(true, std::memory_order_release);
        }
        q_cv.notify_all();
        engine::Qwen4expPressureResult r;
        {
            std::unique_lock<std::mutex> dl(dbg_mu);
            dbg_cv.wait(dl, [&] { return dbg_pressure_done.load(std::memory_order_acquire); });
            r = dbg_pressure_result;
        }
        const PrefixStats ps = prefixStatsSnapshot();
        std::string b =
            "{\"evaluated\":" + std::string(r.evaluated ? "true" : "false") +
            ",\"level_before\":" + std::to_string(r.level_before) +
            ",\"level\":" + std::to_string(r.level) +
            ",\"level1_evicted\":" + std::to_string(r.level1_evicted) +
            ",\"level2_evicted\":" + std::to_string(r.level2_evicted) +
            ",\"nodes_removed\":" + std::to_string(r.nodes_removed) +
            ",\"register_rejected\":" + std::string(r.register_rejected ? "true" : "false") +
            ",\"snapshot_paused\":" + std::string(r.snapshot_paused ? "true" : "false") +
            ",\"live_bytes\":" + std::to_string(r.live_bytes) +
            ",\"quota_bytes\":" + std::to_string(r.quota_bytes) +
            ",\"checkpoint_overhead_bytes\":" + std::to_string(r.checkpoint_overhead_bytes) +
            ",\"prefix\":{\"requests\":" + std::to_string(ps.requests) +
            ",\"computed_new\":" + std::to_string(ps.computed_new) +
            ",\"resumed\":" + std::to_string(ps.resumed) +
            ",\"recomputed_after_eviction\":" + std::to_string(ps.recomputed_after_eviction) +
            ",\"seeded_tokens_total\":" + std::to_string(ps.seeded_tokens_total) +
            ",\"registrations\":" + std::to_string(ps.registrations) +
            ",\"checkpoints\":" + std::to_string(ps.checkpoints) +
            ",\"evictions\":" + std::to_string(ps.evictions) + "}}";
        sendResponse(fd, 200, "application/json; charset=utf-8", b);
    }

    void handleHealth(int fd) {
        const int rs = ready_state.load(std::memory_order_acquire);
        const char* status = rs == 1 ? "ok" : (rs == 2 ? "error" : "loading");
        std::string detail;
        {
            std::lock_guard<std::mutex> lk(ready_mu);
            detail = ready_detail;
        }
        const std::uint32_t activeNow = active_count.load(std::memory_order_acquire);
        const std::uint64_t outstanding = outstanding_atomic.load(std::memory_order_acquire);
        std::string body = "{\"status\":" + jsonStr(status) + ",\"model\":" +
                           jsonStr(config.model_id) + ",\"weights\":" + jsonStr(status) +
                           ",\"scheduler\":" + jsonStr(activeNow > 0 ? "busy" : "idle") +
                           ",\"active\":" + std::to_string(activeNow) +
                           ",\"queued\":" + std::to_string(outstanding > activeNow
                                                              ? outstanding - activeNow
                                                              : 0) +
                           ",\"outstanding\":" + std::to_string(outstanding) +
                           ",\"max_queue\":" + std::to_string(config.max_queue) +
                           ",\"max_concurrent\":" + std::to_string(config.max_concurrent) +
                           ",\"max_ctx\":" + std::to_string(config.max_ctx) +
                           ",\"workers\":" + std::to_string(config.workers) +
                           ",\"heartbeat_ms\":" + std::to_string(config.heartbeat_ms) +
                           ",\"jobs_submitted\":" +
                           std::to_string(jobs_submitted.load(std::memory_order_relaxed)) +
                           ",\"jobs_completed\":" +
                           std::to_string(jobs_completed.load(std::memory_order_relaxed));
        // J-wire：前缀三态/登记/驱逐累计观测（仅 prefix_enabled 时出现；开关关与 J05 相同）。
        if (config.prefix_enabled) {
            const PrefixStats ps = prefixStatsSnapshot();
            body += ",\"prefix\":{\"enabled\":" + std::string(ps.enabled ? "true" : "false") +
                    ",\"requests\":" + std::to_string(ps.requests) +
                    ",\"computed_new\":" + std::to_string(ps.computed_new) +
                    ",\"resumed\":" + std::to_string(ps.resumed) +
                    ",\"recomputed_after_eviction\":" +
                    std::to_string(ps.recomputed_after_eviction) +
                    ",\"seeded_tokens_total\":" + std::to_string(ps.seeded_tokens_total) +
                    ",\"registrations\":" + std::to_string(ps.registrations) +
                    ",\"register_rejected\":" + std::to_string(ps.register_rejected) +
                    ",\"checkpoints\":" + std::to_string(ps.checkpoints) +
                    ",\"evictions\":" + std::to_string(ps.evictions) + "}";
        }
        // K04 autotune：仅当 serveMain 设置了决策状态时出现（默认空 → 字段不出现，与 J05 一致）。
        std::string autotune;
        {
            std::lock_guard<std::mutex> lk(autotune_mu);
            autotune = autotune_status;
        }
        if (!autotune.empty()) body += ",\"autotune\":" + autotune;
        body += ",\"detail\":" + jsonStr(detail) + "}";
        sendResponse(fd, 200, "application/json; charset=utf-8", body);
    }

    void handleModels(int fd) {
        if (!ready()) {
            sendError(fd, 503, "model_not_ready", "weights are not loaded yet");
            return;
        }
        const std::string body =
            "{\"object\":\"list\",\"data\":[{\"id\":" + jsonStr(config.model_id) +
            ",\"object\":\"model\",\"owned_by\":\"local\",\"context_length\":" +
            std::to_string(config.max_ctx) + ",\"max_output_tokens\":" +
            std::to_string(config.max_max_tokens) + "}]}";
        sendResponse(fd, 200, "application/json; charset=utf-8", body);
    }

    void handleCancelBody(int fd, const HttpRequest& req) {
        JVal v;
        std::string err;
        if (!JParser(req.body).parse(&v, &err) || v.type != JVal::Obj) {
            sendError(fd, 400, "invalid_json", "request body must be a JSON object: " + err);
            return;
        }
        for (const auto& kv : v.obj) {
            if (kv.first != "request_id") {
                sendError(fd, 400, "unsupported_parameter",
                          "field '" + kv.first + "' is not supported");
                return;
            }
        }
        const JVal* idv = v.find("request_id");
        if (idv == nullptr || idv->type != JVal::Str || idv->s.empty()) {
            sendError(fd, 400, "invalid_request", "request_id (non-empty string) is required");
            return;
        }
        handleCancelId(fd, idv->s);
    }

    void handleCancelId(int fd, const std::string& id) {
        ReqPtr req;
        {
            std::lock_guard<std::mutex> lk(reg_mu);
            auto it = registry.find(id);
            if (it != registry.end()) req = it->second;
        }
        if (!req) {
            sendError(fd, 404, "request_not_found", "unknown request_id: " + id);
            return;
        }
        // 找茬 N3：终态判定与置位在同一临界区完成——若此刻已是终态 → already_finished；
        // 否则置 cancel_requested 后终态一律为 cancelled（finalizeTerminal 对
        // Done×cancel 竞态以取消为准），所以 cancelled:true 的确认与 SSE/JSON 终态一致。
        RequestSnapshot snap;
        bool already = false;
        engine::Qwen4expSchedJobId job = engine::kQwen4expSchedInvalidJob;
        {
            std::lock_guard<std::mutex> lk(req->m);
            if (terminal(req->state)) {
                already = true;
                snap = snapshotLocked(*req);
            } else {
                req->cancel_requested = true;
                job = req->job_id;
            }
        }
        if (already) {
            const std::string body = "{\"request_id\":" + jsonStr(id) +
                                     ",\"cancelled\":false,\"accepted\":false,"
                                     "\"already_finished\":true,\"state\":" + jsonStr(snap.state) +
                                     ",\"finish_reason\":" + jsonStr(snap.finish_reason) + "}";
            sendResponse(fd, 200, "application/json; charset=utf-8", body);
            return;
        }
        if (job != engine::kQwen4expSchedInvalidJob) sched.request_cancel(job);
        q_cv.notify_all();  // 若还在 J05 队列里（未提交），唤醒调度线程按取消收尾
        {
            std::lock_guard<std::mutex> lk(req->m);
            snap = snapshotLocked(*req);
        }
        const std::string body = "{\"request_id\":" + jsonStr(id) +
                                 ",\"cancelled\":true,\"accepted\":true,\"state\":" +
                                 jsonStr(snap.state) + "}";
        sendResponse(fd, 200, "application/json; charset=utf-8", body);
    }

    struct ChatParams {
        std::string id;
        std::string payload_key;
        std::string prompt_text;
        std::vector<std::int32_t> ids;
        std::uint32_t max_tokens = 0;
        bool stream = false;
        std::string domain;  // J-wire：生效隔离域（空 = 本请求不走前缀）
    };

    static bool validRequestId(const std::string& s) {
        if (s.empty() || s.size() > 128) return false;
        // 服务端自动生成的 id 用 "srv-" 前缀（保留命名空间）：客户端不得使用该前缀，
        // 避免与自动生成的 id 相撞（找茬 N6）。
        if (s.rfind("srv-", 0) == 0) return false;
        for (unsigned char c : s) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == ':';
            if (!ok) return false;
        }
        return true;
    }

    std::string makePayloadKey(const std::vector<std::int32_t>& ids, std::uint32_t maxTokens,
                               const std::string& domain = std::string()) const {
        std::string k = std::to_string(ids.size());
        k.push_back(':');
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (i > 0) k.push_back(',');
            k += std::to_string(ids[i]);
        }
        k += "|mt=" + std::to_string(maxTokens);
        if (!domain.empty()) k += "|dom=" + domain;
        return k;
    }

    void handleChat(int fd, const HttpRequest& req) {
        if (!ready()) {
            sendError(fd, 503, "model_not_ready", "weights are not loaded yet");
            return;
        }
        if (const std::string* ct = req.header("content-type")) {
            if (ct->compare(0, 16, "application/json") != 0) {
                sendError(fd, 415, "unsupported_media_type", "Content-Type must be application/json");
                return;
            }
        }
        JVal v;
        std::string jerr;
        if (!JParser(req.body).parse(&v, &jerr) || v.type != JVal::Obj) {
            sendError(fd, 400, "invalid_json",
                      "request body must be a JSON object: " + (jerr.empty() ? "not an object" : jerr));
            return;
        }
        for (const auto& kv : v.obj) {
            const std::string& k = kv.first;
            if (k == "model" || k == "messages" || k == "max_tokens" || k == "stream" ||
                k == "request_id") {
                continue;
            }
            // J-wire：仅 prefix_enabled 时接受可选隔离域 "domain"（开关关 = 未知字段拒绝，
            // 与 J05 现状逐字节一致）。
            if (k == "domain" && config.prefix_enabled) continue;
            sendError(fd, 400, "unsupported_parameter",
                      "field '" + k + "' is not supported (greedy-only local service)");
            return;
        }
        if (const JVal* mv = v.find("model")) {
            if (mv->type != JVal::Str) {
                sendError(fd, 400, "invalid_request", "model must be a string");
                return;
            }
            if (mv->s != config.model_id) {
                sendError(fd, 404, "model_not_found", "unknown model: " + mv->s);
                return;
            }
        }
        const JVal* msgs = v.find("messages");
        if (msgs == nullptr || msgs->type != JVal::Arr || msgs->arr.empty()) {
            sendError(fd, 400, "invalid_request", "messages (non-empty array) is required");
            return;
        }
        std::string promptText;
        for (const JVal& m : msgs->arr) {
            if (m.type != JVal::Obj) {
                sendError(fd, 400, "invalid_request", "each message must be an object");
                return;
            }
            for (const auto& kv : m.obj) {
                if (kv.first != "role" && kv.first != "content") {
                    sendError(fd, 400, "unsupported_parameter",
                              "message field '" + kv.first + "' is not supported");
                    return;
                }
            }
            const JVal* role = m.find("role");
            const JVal* content = m.find("content");
            if (role == nullptr || role->type != JVal::Str || content == nullptr ||
                content->type != JVal::Str) {
                sendError(fd, 400, "invalid_request",
                          "each message needs string role and string content");
                return;
            }
            if (role->s != "system" && role->s != "user" && role->s != "assistant") {
                sendError(fd, 400, "invalid_request", "unsupported role: " + role->s);
                return;
            }
            promptText += role->s + ": " + content->s + "\n";
        }
        if (promptText.empty()) {
            sendError(fd, 400, "empty_prompt", "prompt is empty");
            return;
        }
        bool stream = false;
        if (const JVal* sv = v.find("stream")) {
            if (sv->type != JVal::Bool) {
                sendError(fd, 400, "invalid_request", "stream must be a boolean");
                return;
            }
            stream = sv->b;
        }
        bool haveMaxTokens = false;
        std::uint32_t maxTokens = 0;
        if (const JVal* mt = v.find("max_tokens")) {
            if (mt->type != JVal::Num || !mt->isInt || mt->i <= 0 ||
                mt->i > static_cast<long long>(config.max_max_tokens)) {
                sendError(fd, 400, "invalid_request",
                          "max_tokens must be an integer in [1, " +
                              std::to_string(config.max_max_tokens) + "]");
                return;
            }
            haveMaxTokens = true;
            maxTokens = static_cast<std::uint32_t>(mt->i);
        }
        std::string requestId;
        bool haveBodyId = false;
        if (const JVal* rv = v.find("request_id")) {
            if (rv->type != JVal::Str) {
                sendError(fd, 400, "invalid_request", "request_id must be a string");
                return;
            }
            requestId = rv->s;
            haveBodyId = true;
        }
        if (const std::string* hv = req.header("x-request-id")) {
            if (haveBodyId && requestId != *hv) {
                sendError(fd, 400, "invalid_request",
                          "request_id body field conflicts with X-Request-Id header");
                return;
            }
            if (!haveBodyId) requestId = *hv;
        }
        if (!requestId.empty()) {
            if (!validRequestId(requestId)) {
                sendError(fd, 400, "invalid_request",
                          "request_id must be 1..128 chars of [A-Za-z0-9._:-] and must not "
                          "start with reserved prefix 'srv-'");
                return;
            }
        } else {
            requestId = "srv-" + std::to_string(id_seq.fetch_add(1, std::memory_order_relaxed) + 1);
        }
        // J-wire：可选隔离域（请求字段 domain 优先；缺省/空 → 服务默认域 prefix_default_domain；
        // 两者都空 → 本请求不走前缀。开关关时 domain 恒空）。
        std::string effectiveDomain;
        if (config.prefix_enabled) {
            std::string bodyDomain;
            if (const JVal* dv = v.find("domain")) {
                if (dv->type != JVal::Str) {
                    sendError(fd, 400, "invalid_request", "domain must be a string");
                    return;
                }
                bodyDomain = dv->s;
                if (bodyDomain.size() > engine::kQwen4expPrefixFingerprintMaxBytes ||
                    bodyDomain.find('\0') != std::string::npos) {
                    sendError(fd, 400, "invalid_request",
                              "domain must be <= 256 bytes and contain no NUL");
                    return;
                }
            }
            effectiveDomain = !bodyDomain.empty() ? bodyDomain : config.prefix_default_domain;
        }
        // tokenize（钩子互斥）
        std::vector<std::int32_t> ids;
        std::string encErr;
        {
            std::lock_guard<std::mutex> tl(tok_mu);
            if (!hooks.encode || !hooks.encode(promptText, &ids, &encErr)) {
                sendError(fd, 400, "tokenize_failed",
                          "prompt encoding failed: " + (encErr.empty() ? "unknown error" : encErr));
                return;
            }
        }
        if (ids.empty()) {
            sendError(fd, 400, "empty_prompt", "prompt encodes to zero tokens");
            return;
        }
        const std::uint32_t promptTokens = static_cast<std::uint32_t>(ids.size());
        if (promptTokens >= config.max_ctx) {
            sendError(fd, 400, "capacity_exceeded",
                      "prompt tokens (" + std::to_string(promptTokens) + ") exceed max_ctx (" +
                          std::to_string(config.max_ctx) + ")");
            return;
        }
        if (!haveMaxTokens) {
            const std::uint32_t remaining = config.max_ctx - promptTokens;
            maxTokens = std::min(config.default_max_tokens, remaining);
        } else if (static_cast<std::uint64_t>(promptTokens) + maxTokens > config.max_ctx) {
            sendError(fd, 400, "capacity_exceeded",
                      "prompt_tokens + max_tokens exceeds max_ctx (" +
                          std::to_string(config.max_ctx) + ")");
            return;
        }
        ChatParams p;
        p.id = requestId;
        p.prompt_text = std::move(promptText);
        p.ids = std::move(ids);
        p.max_tokens = maxTokens;
        p.stream = stream;
        p.domain = effectiveDomain;
        p.payload_key = makePayloadKey(p.ids, maxTokens, p.domain);
        ReqPtr reqPtr;
        const int rc = submitChat(p, &reqPtr);
        if (rc == 409) {
            sendError(fd, 409, "duplicate_request_id",
                      "request_id already used with a different payload: " + requestId);
            return;
        }
        if (rc == 429) {
            sendError(fd, 429, "queue_full",
                      "too many outstanding requests (max_queue=" +
                          std::to_string(config.max_queue) + ")");
            return;
        }
        if (rc == 503) {
            sendError(fd, 503, "shutting_down", "server is shutting down");
            return;
        }
        if (p.stream) {
            streamResponse(fd, reqPtr);
        } else {
            waitResponse(fd, reqPtr);
        }
    }

    int submitChat(const ChatParams& p, ReqPtr* out) {
        std::lock_guard<std::mutex> lk(reg_mu);
        auto it = registry.find(p.id);
        if (it != registry.end()) {
            if (it->second->payload_key != p.payload_key) return 409;
            *out = it->second;
            return 0;
        }
        if (stopping.load(std::memory_order_acquire)) return 503;
        if (outstanding_count >= config.max_queue) {
            rejected_count.fetch_add(1, std::memory_order_relaxed);
            return 429;
        }
        auto req = std::make_shared<Req>();
        req->id = p.id;
        req->serial = serial_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        req->payload_key = p.payload_key;
        req->prompt_ids = p.ids;
        req->max_tokens = p.max_tokens;
        req->stream = p.stream;
        req->created_unix = static_cast<std::uint64_t>(::time(nullptr));
        req->prompt_tokens = static_cast<std::uint32_t>(p.ids.size());
        req->prefix_domain = p.domain;
        if (rt::qprof::enabled()) {
            req->prof_req = rt::qprof::nextRequestId();
            req->prof_arrival = rt::qprof::nowNs();
            rt::qprof::noteRequestArrival(req->prof_req, "serve");
        }
        registry[p.id] = req;
        ++outstanding_count;
        outstanding_atomic.store(outstanding_count, std::memory_order_release);
        {
            std::lock_guard<std::mutex> ql(q_mu);
            pending.push_back(req);
        }
        q_cv.notify_all();
        *out = req;
        return 0;
    }

    std::string planJson(const RequestSnapshot& s) const {
        std::string o = "{\"model\":" + jsonStr(config.model_id) +
                        ",\"max_ctx\":" + std::to_string(config.max_ctx) +
                        ",\"policy\":\"round_robin\",\"blocks_run\":" +
                        std::to_string(s.blocks_run) +
                        ",\"session_position\":" + std::to_string(s.session_position) +
                        ",\"tokens_seen\":" + std::to_string(s.tokens_seen);
        // J-wire：前缀三态观测（仅本请求走了前缀路径才出现；开关关/无域 = 响应与 J05 相同）。
        if (!s.prefix_outcome.empty()) {
            o += ",\"prefix\":{\"domain\":" + jsonStr(s.prefix_domain) +
                 ",\"outcome\":" + jsonStr(s.prefix_outcome) +
                 ",\"lookup\":" + jsonStr(s.prefix_lookup) +
                 ",\"seeded_tokens\":" + std::to_string(s.prefix_seeded_tokens) +
                 ",\"saved_prefill_steps\":" + std::to_string(s.prefix_seeded_tokens) +
                 ",\"checkpoint_id\":" + std::to_string(s.prefix_checkpoint_id) + "}";
        }
        o += "}";
        return o;
    }

    std::string tokenIdsJson(const std::vector<std::int32_t>& toks) const {
        std::string o = "[";
        for (std::size_t i = 0; i < toks.size(); ++i) {
            if (i > 0) o.push_back(',');
            o += std::to_string(toks[i]);
        }
        o.push_back(']');
        return o;
    }

    static std::string contentOf(const Req& req) {
        std::string all;
        for (const auto& b : req.token_bytes) all += b;
        return sanitizeUtf8(all);
    }

    void waitResponse(int fd, const ReqPtr& req) {
        for (;;) {
            bool term = false;
            RequestSnapshot snap;
            std::string content;
            {
                std::unique_lock<std::mutex> lk(req->m);
                if (!terminal(req->state)) {
                    req->cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                term = terminal(req->state);
                if (term) {
                    snap = snapshotLocked(*req);
                    content = contentOf(*req);
                }
            }
            if (term) {
                if (snap.state == "failed") {
                    sendError(fd, 500, snap.error_code.empty() ? "generation_failed"
                                                               : snap.error_code,
                              snap.error_message);
                    return;
                }
                const std::size_t completion = snap.token_ids.size();
                const std::uint64_t total =
                    static_cast<std::uint64_t>(snap.prompt_tokens) + completion;
                std::string body = "{\"id\":" + jsonStr("chatcmpl-" + snap.id) +
                                   ",\"object\":\"chat.completion\",\"created\":" +
                                   std::to_string(req->created_unix) + ",\"model\":" +
                                   jsonStr(config.model_id) + ",\"request_id\":" + jsonStr(snap.id) +
                                   ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\","
                                   "\"content\":" +
                                   jsonStr(content) + "},\"finish_reason\":" +
                                   jsonStr(snap.finish_reason) + "}],\"token_ids\":" +
                                   tokenIdsJson(snap.token_ids) + ",\"finish_reason\":" +
                                   jsonStr(snap.finish_reason) + ",\"cancelled\":" +
                                   (snap.state == "cancelled" ? "true" : "false") +
                                   ",\"usage\":{\"prompt_tokens\":" +
                                   std::to_string(snap.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(completion) +
                                   ",\"total_tokens\":" + std::to_string(total) +
                                   "},\"plan\":" + planJson(snap) + "}";
                sendResponse(fd, 200, "application/json; charset=utf-8", body);
                return;
            }
            if (peerClosed(fd)) {
                cancelReq(req);
                return;
            }
        }
    }

    bool sseEvent(int fd, const char* event, const std::string& data) {
        std::string s = "event: ";
        s += event;
        s += "\ndata: ";
        s += data;
        s += "\n\n";
        return sendAll(fd, s);
    }

    void streamResponse(int fd, const ReqPtr& req) {
        std::string head = "HTTP/1.1 200 OK\r\n";
        head += "Content-Type: text/event-stream; charset=utf-8\r\n";
        head += "Cache-Control: no-cache\r\n";
        head += "X-Accel-Buffering: no\r\n";
        head += "X-Request-Id: " + req->id + "\r\n";
        head += "Connection: close\r\n\r\n";
        if (!sendAll(fd, head)) {
            cancelReq(req);
            return;
        }
        auto lastWrite = std::chrono::steady_clock::now();
        const std::chrono::milliseconds heartbeat(config.heartbeat_ms);
        std::string pending;
        std::size_t sentTokens = 0;
        std::uint64_t eventIndex = 0;
        for (;;) {
            std::vector<std::string> newBytes;
            std::vector<std::int32_t> newToks;
            bool term = false;
            RequestSnapshot snap;
            {
                std::unique_lock<std::mutex> lk(req->m);
                if (req->tokens.size() <= sentTokens && !terminal(req->state)) {
                    req->cv.wait_for(lk, std::chrono::milliseconds(20));
                }
                while (sentTokens < req->tokens.size()) {
                    newBytes.push_back(req->token_bytes[sentTokens]);
                    newToks.push_back(req->tokens[sentTokens]);
                    ++sentTokens;
                }
                term = terminal(req->state);
                if (term) snap = snapshotLocked(*req);
            }
            for (std::size_t i = 0; i < newBytes.size(); ++i) {
                pending += newBytes[i];
                std::string text = takeCompleteUtf8(pending);
                if (!text.empty()) {
                    const std::string data = "{\"request_id\":" + jsonStr(req->id) +
                                             ",\"index\":" + std::to_string(eventIndex) +
                                             ",\"token_id\":" + std::to_string(newToks[i]) +
                                             ",\"text\":" + jsonStr(text) + "}";
                    if (!sseEvent(fd, "delta", data)) {
                        cancelReq(req);
                        return;
                    }
                    lastWrite = std::chrono::steady_clock::now();
                    ++eventIndex;
                }
            }
            if (term) {
                std::string tail = flushUtf8(pending);
                if (!tail.empty()) {
                    const std::string data = "{\"request_id\":" + jsonStr(req->id) +
                                             ",\"index\":" + std::to_string(eventIndex) +
                                             ",\"token_id\":-1,\"text\":" + jsonStr(tail) + "}";
                    if (!sseEvent(fd, "delta", data)) {
                        cancelReq(req);
                        return;
                    }
                    lastWrite = std::chrono::steady_clock::now();
                    ++eventIndex;
                }
                const std::size_t completion = snap.token_ids.size();
                const std::uint64_t total =
                    static_cast<std::uint64_t>(snap.prompt_tokens) + completion;
                std::string data = "{\"request_id\":" + jsonStr(snap.id) +
                                   ",\"finish_reason\":" + jsonStr(snap.finish_reason) +
                                   ",\"cancelled\":" +
                                   (snap.state == "cancelled" ? "true" : "false") +
                                   ",\"token_ids\":" + tokenIdsJson(snap.token_ids) +
                                   ",\"usage\":{\"prompt_tokens\":" +
                                   std::to_string(snap.prompt_tokens) +
                                   ",\"completion_tokens\":" + std::to_string(completion) +
                                   ",\"total_tokens\":" + std::to_string(total) +
                                   "},\"plan\":" + planJson(snap);
                if (snap.state == "failed") {
                    data += ",\"error\":{\"code\":" +
                            jsonStr(snap.error_code.empty() ? "generation_failed"
                                                            : snap.error_code) +
                            ",\"message\":" + jsonStr(snap.error_message) + "}";
                }
                data += "}";
                sseEvent(fd, "done", data);
                return;
            }
            if (newBytes.empty()) {
                if (peerClosed(fd)) {
                    cancelReq(req);
                    return;
                }
                // 找茬 B2：空闲（无 delta）超过 heartbeat_ms 发一行 SSE 注释帧
                // ": keepalive\n\n"——注释行不进入 data 帧语义（不产生事件），只保活；
                // 同时让半开连接最迟在一个心跳周期内撞上写失败被回收。
                if (config.heartbeat_ms > 0 &&
                    std::chrono::steady_clock::now() - lastWrite >= heartbeat) {
                    if (!sendAll(fd, ": keepalive\n\n")) {
                        cancelReq(req);
                        return;
                    }
                    lastWrite = std::chrono::steady_clock::now();
                }
            }
        }
    }

    // ---- 生命周期 ----

    bool ready() const { return ready_state.load(std::memory_order_acquire) == 1; }

    void setReady(bool ok, std::string detail) {
        {
            std::lock_guard<std::mutex> lk(ready_mu);
            ready_detail = std::move(detail);
        }
        ready_state.store(ok ? 1 : 2, std::memory_order_release);
    }

    bool start(std::string* error) {
        if (started.load(std::memory_order_acquire)) return true;
        // 只绑定 IPv4 loopback：硬编码 127.0.0.1（无外部接口配置）。
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            if (error) *error = "socket() failed";
            return false;
        }
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config.port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // 127.0.0.1
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            if (error) *error = "bind 127.0.0.1:" + std::to_string(config.port) + " failed: " +
                                std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (::listen(fd, 32) != 0) {
            if (error) *error = std::string("listen failed: ") + std::strerror(errno);
            ::close(fd);
            return false;
        }
        sockaddr_in got{};
        socklen_t gl = sizeof(got);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&got), &gl) == 0) {
            char ip[INET_ADDRSTRLEN] = {0};
            ::inet_ntop(AF_INET, &got.sin_addr, ip, sizeof(ip));
            bound_host = ip;
            bound_port = ntohs(got.sin_port);
        }
        listen_fd = fd;
        stopping.store(false, std::memory_order_release);
        sched_stop = false;
        started.store(true, std::memory_order_release);
        accept_thread = std::thread([this] { acceptLoop(); });
        sched_thread = std::thread([this] { schedulerLoop(); });
        workers.reserve(config.workers);
        for (std::uint32_t i = 0; i < config.workers; ++i) {
            workers.emplace_back([this] { workerLoop(); });
        }
        return true;
    }

    void stop() {
        if (!started.load(std::memory_order_acquire)) return;
        stopping.store(true, std::memory_order_release);
        if (accept_thread.joinable()) accept_thread.join();
        {
            std::lock_guard<std::mutex> lk(q_mu);
            sched_stop = true;
        }
        q_cv.notify_all();
        if (sched_thread.joinable()) sched_thread.join();
        // 找茬 N5：关停时把仍在途连接的写超时调短（200 ms），半开不读的 SSE 客户端
        // 最多让 worker 多等 200 ms，而不是 SO_SNDTIMEO 5 s × workers。
        {
            std::lock_guard<std::mutex> lk(fd_mu);
            timeval shortTv{0, 200 * 1000};
            for (int fd : open_fds) {
                ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &shortTv, sizeof(shortTv));
            }
        }
        conn_cv.notify_all();
        for (auto& t : workers) {
            if (t.joinable()) t.join();
        }
        workers.clear();
        if (listen_fd >= 0) {
            ::close(listen_fd);
            listen_fd = -1;
        }
        started.store(false, std::memory_order_release);
    }
};

// ---------------------------------------------------------------------------
// Server 转发
// ---------------------------------------------------------------------------

Server::Server(rt::PipelineCache& cache, rt::QueueSet& queues, rt::BufferPool& pool,
               const engine::Qwen4expPlan& plan, const engine::Qwen4expWeights& weights,
               ServeConfig config, TokenizerHooks hooks)
    : impl_(std::make_unique<Impl>(cache, queues, pool, plan, weights, std::move(config),
                                   std::move(hooks))) {}

// 批1 接线：会话侧消费面（只读预算出参）。池由 serveMain 经注入器写入（成员私有）。
const engine::OverMemSlotBudget& Server::shared_slot_budget() const {
    return impl_->slot_budget;
}
void Server::inject_shared_slot_pools(std::vector<std::unique_ptr<rt::VESlotPool>> pools) {
    // 池禁拷贝/移动：转 shared_ptr 共享所有权（多请求共享，首会话结束不析构）。
    impl_->shared_slot_pools.clear();
    impl_->shared_slot_pools.reserve(pools.size());
    for (auto& p : pools) {
        impl_->shared_slot_pools.push_back(std::shared_ptr<rt::VESlotPool>(p.release()));
    }
}
void Server::inject_slot_budget(const engine::OverMemSlotBudget& budget) {
    impl_->slot_budget = budget;
}
// 会话侧消费面（Impl 内 startReq 使用）。
std::vector<std::shared_ptr<rt::VESlotPool>> Server::take_shared_slot_pools() {
    return impl_->shared_slot_pools;  // 复制 shared_ptr：多请求共享，首会话结束不析构
}
void Server::set_session_budget(engine::OverMemSlotBudget* budget) {
    impl_->session_budget = budget;
}
engine::OverMemSlotBudget* Server::shared_slot_budget_ref() { return &impl_->slot_budget; }
// 批1 测试 seam：注入 overmem 池/预算，下一个请求会话即带该预算走真实 startReq 复核链。
void Server::test_inject_overmem_for_test(
    std::vector<std::shared_ptr<rt::VESlotPool>> pools,
    const engine::OverMemSlotBudget& budget) {
    impl_->shared_slot_pools = std::move(pools);
    impl_->slot_budget = budget;
    impl_->session_budget = &impl_->slot_budget;
}

Server::~Server() = default;

bool Server::start(std::string* error) { return impl_->start(error); }
void Server::stop() { impl_->stop(); }
bool Server::running() const { return impl_->started.load(std::memory_order_acquire); }
void Server::setReady(bool ready, std::string detail) { impl_->setReady(ready, std::move(detail)); }
bool Server::ready() const { return impl_->ready(); }
std::string Server::readyDetail() const {
    std::lock_guard<std::mutex> lk(impl_->ready_mu);
    return impl_->ready_detail;
}
std::uint16_t Server::port() const { return impl_->bound_port; }
std::string Server::boundHost() const { return impl_->bound_host; }

bool Server::snapshot(const std::string& request_id, RequestSnapshot* out) const {
    Impl::ReqPtr req;
    {
        std::lock_guard<std::mutex> lk(impl_->reg_mu);
        auto it = impl_->registry.find(request_id);
        if (it != impl_->registry.end()) req = it->second;
        else {
            auto sit = impl_->completed_snaps.find(request_id);
            if (sit != impl_->completed_snaps.end()) {
                if (out != nullptr) *out = sit->second.snap;
                return true;
            }
            return false;
        }
    }
    std::lock_guard<std::mutex> rl(req->m);
    if (out != nullptr) *out = impl_->snapshotLocked(*req);
    return true;
}

std::vector<BlockLogEntry> Server::blockLog() const {
    std::lock_guard<std::mutex> lk(impl_->log_mu);
    return impl_->block_log_snapshot;
}
std::uint64_t Server::jobsSubmitted() const {
    return impl_->jobs_submitted.load(std::memory_order_relaxed);
}
std::uint64_t Server::jobsCompleted() const {
    return impl_->jobs_completed.load(std::memory_order_relaxed);
}
std::uint64_t Server::requestsRejected() const {
    return impl_->rejected_count.load(std::memory_order_relaxed);
}
std::uint32_t Server::activeRequests() const {
    return impl_->active_count.load(std::memory_order_acquire);
}

PrefixStats Server::prefixStats() const { return impl_->prefixStatsSnapshot(); }

void Server::setAutotuneStatus(const std::string& json) {
    std::lock_guard<std::mutex> lk(impl_->autotune_mu);
    impl_->autotune_status = json;
}
std::string Server::autotuneStatus() const {
    std::lock_guard<std::mutex> lk(impl_->autotune_mu);
    return impl_->autotune_status;
}

// ---------------------------------------------------------------------------
// `a04 serve` 子命令
// ---------------------------------------------------------------------------

namespace {

volatile sig_atomic_t g_serve_stop = 0;
void handleServeSignal(int) { g_serve_stop = 1; }

bool parseI64(const std::string& text, std::int64_t* out) {
    if (text.empty() || text.size() > 18) return false;
    std::int64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
    }
    *out = v;
    return true;
}

void printServeUsage(const char* program) {
    std::fprintf(stderr,
                 "usage: %s serve --model <dir> [--spec <spec.json>] [--port <N>]\n"
                 "        [--max-ctx <N>] [--workers <N>] [--max-queue <N>]\n"
                 "        [--max-concurrent <N>] [--eos-id <id>]\n"
                 "  env: QWEN4EXP_SERVE_PORT (default 8317), QWEN4EXP_SERVE_WORKERS\n"
                 "       (effective = max(workers, max_queue + 2)), QWEN4EXP_SERVE_MAX_QUEUE (1..64),\n"
                 "       QWEN4EXP_SERVE_MAX_CONCURRENT, QWEN4EXP_SERVE_MAX_BODY,\n"
                 "       QWEN4EXP_SERVE_HEARTBEAT_MS (default 10000; 0 = off),\n"
                 "       QWEN4EXP_SERVE_HOST (only 127.0.0.1)\n"
                 "       QWEN4EXP_PREFIX=1 (default 0; needs QWEN4EXP_PAGED=1) enables J02 prefix\n"
                 "       resume; QWEN4EXP_PREFIX_DOMAIN = default isolation domain (empty = only\n"
                 "       requests carrying a \"domain\" field use prefix)\n"
                 "  overmem (optional; default = full-memory, zero path change):\n"
                 "       --overmem-mode <name> --overmem-budget <bytes>\n"
                 "       [--overmem-source gguf_shard|pack]  (explicit required;\n"
                 "        pack refused; omitted source needs authorized shard)\n",
                 program);
}


// ---------------------------------------------------------------------------
// K04 autotune：serve 侧场景决策接线（仅 QWEN4EXP_AUTOTUNE=1 时启用；默认零变化）
//   - 启动时：联合指纹（spec md5 / model_label / tune 表 md5）→ 冷启动观测（未完成请求、
//     pool 0 字节、load1）→ 决策 → 写 tune/J03/草稿源 env（显式 env 不覆盖）→ 表里的
//     serve 并发/队列覆盖 cfg（显式 env/CLI 不覆盖）→ H03 开关缓存复位；
//   - 运行期（主循环每 ~200ms）：首个请求完成 → 热；load1 越阈（带 10% 回落迟滞）；
//     pool 水位 live/quota 越 0.70 → 高内存；场景键变化即重新决策、重写 env 层开关
//     （tune 组合/草稿源，下一次 append 起生效）并记录日志；serve 并发与 J03 策略在
//     Server 构造时固定（启动态），运行期决策记录中如实标注 apply_scope。
// ---------------------------------------------------------------------------
struct ServeAutotuneState {
    bool enabled = false;
    bool force_baseline = false;
    bool last_load_high = false;
    engine::AutotuneTable table;
    engine::AutotuneActualFingerprint actual;
    std::map<std::string, std::string> explicit_env;  // 启动时快照（getenv 非空 + CLI 显式参数）
    std::string last_scenario_key;
    std::string current_json;
    std::deque<std::string> history;  // 最近 8 条 brief
    std::uint64_t decisions = 0;
    std::uint64_t quota_bytes = 0;
    // 启动时实际固定的 serve 并发/队列与 J03 策略（运行期重决策不热改这些；决策 JSON 的
    // selected 是目标值，同值于启动态之外可能不同——见此字段）。
    std::uint32_t applied_max_concurrent = 0;
    std::uint32_t applied_max_queue = 0;
    bool applied_j03_evict = false;
    bool applied_j03_pressure = false;
    // 运行期重决策的 env 层应用挂起队列（只在无活动请求时写 env，避免 setenv 与在途 getenv 竞争）。
    engine::AutotuneDecision pending;
    bool has_pending = false;
};

std::string autotuneStatusJson(const ServeAutotuneState& st) {
    std::string o = "{\"enabled\":true,\"force_baseline\":";
    o += st.force_baseline ? "true" : "false";
    o += ",\"decisions\":" + std::to_string(st.decisions);
    o += ",\"current\":";
    o += st.current_json.empty() ? std::string("null") : st.current_json;
    o += ",\"history\":[";
    for (std::size_t i = 0; i < st.history.size(); ++i) {
        if (i != 0) o += ",";
        o += st.history[i];
    }
    o += "],\"applied_at_startup\":{\"max_concurrent\":" +
         std::to_string(st.applied_max_concurrent) + ",\"max_queue\":" +
         std::to_string(st.applied_max_queue) + ",\"j03_evict\":" +
         (st.applied_j03_evict ? "true" : "false") + ",\"j03_pressure\":" +
         (st.applied_j03_pressure ? "true" : "false") + "}";
    o += ",\"apply_scope\":{\"tune_combo\":\"live: env re-applied when no request is active (H03 cache reset); deferred while requests are active\","
         "\"draft_env\":\"live: serve does not consume SPEC/DRAFT_SOURCE\","
         "\"serve_concurrency\":\"startup-only: fixed when Server is constructed\","
         "\"j03_policy\":\"startup-only: evictor reads env at construction\"}}";
    return o;
}

double serveLoad1() {
    double l[1] = {0.0};
    if (::getloadavg(l, 1) == 1 && std::isfinite(l[0]) && l[0] >= 0.0) return l[0];
    return 0.0;
}

std::uint64_t serveQuotaBytes() {
    const char* v = std::getenv("QWEN4EXP_J03_QUOTA_BYTES");
    if (v == nullptr || v[0] == '\0') return 0;
    std::uint64_t q = 0;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0;
        if (q > (UINT64_MAX - 9) / 10) return 0;
        q = q * 10 + static_cast<std::uint64_t>(*p - '0');
    }
    return q;
}

std::map<std::string, std::string> autotuneExplicitEnvSnapshot() {
    std::map<std::string, std::string> m;
    for (int i = 0; i < engine::kAutotuneKnobCount; ++i) {
        const char* name = engine::autotuneKnobEnv(i);
        if (name == nullptr || name[0] == '\0') continue;
        if (const char* v = std::getenv(name)) m[name] = v;
    }
    return m;
}

void autotuneResetH03Cache() {
    for (int sw = 0; sw < 5; ++sw) engine::h03_set_switch(static_cast<engine::H03Switch>(sw), -1);
}

}  // namespace

int serveMain(int argc, char** argv) {
    rt::qprof::AutoDump qprof_auto_dump;
    namespace fs = std::filesystem;
    ServeConfig cfg;
    cfg.port = 8317;
    std::string modelDir;
    std::string specPath;
    std::int64_t eosId = -1;
    bool portSet = false;
    bool maxConcurrentSet = false;  // K04：CLI 显式参数（优先级高于场景表）
    bool maxQueueSet = false;
    // VC04 五入口参数面（原始值；present = 是否带了任一 --overmem-* 参数）。
    bool ovPresent = false;
    std::string ovMode, ovBudget, ovSource;

    // env 覆盖默认值（CLI 选项优先于 env）。
    auto envUint = [](const char* name, std::uint64_t maxV, std::uint64_t* out) -> bool {
        *out = 0;  // K04 修复：未设时清零，避免上一项 env 的值泄漏到本项（如 MAX_CONCURRENT→MAX_BODY）
        const char* v = std::getenv(name);
        if (v == nullptr || v[0] == '\0') return true;
        std::uint64_t x = 0;
        if (!parseUint(v, &x) || x > maxV) {
            std::fprintf(stderr, "a04 serve: %s 非法: '%s'\n", name, v);
            return false;
        }
        *out = x;
        return true;
    };
    if (const char* host = std::getenv("QWEN4EXP_SERVE_HOST")) {
        if (host[0] != '\0' && std::strcmp(host, "127.0.0.1") != 0) {
            std::fprintf(stderr,
                         "a04 serve: QWEN4EXP_SERVE_HOST='%s' 被拒（服务仅绑定 127.0.0.1，"
                         "不接受外部接口）\n",
                         host);
            return a04::kExitInvalidUsage;
        }
    }
    {
        std::uint64_t v = 0;
        if (!envUint("QWEN4EXP_SERVE_PORT", 65535, &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.port = static_cast<std::uint16_t>(v);
        if (!envUint("QWEN4EXP_SERVE_MAX_CTX", (1u << 24), &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.max_ctx = static_cast<std::uint32_t>(v);
        if (!envUint("QWEN4EXP_SERVE_WORKERS", 64, &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.workers = static_cast<std::uint32_t>(v);
        if (!envUint("QWEN4EXP_SERVE_MAX_QUEUE", 64, &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.max_queue = static_cast<std::uint32_t>(v);
        if (!envUint("QWEN4EXP_SERVE_HEARTBEAT_MS", 600000, &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.heartbeat_ms = static_cast<std::uint32_t>(v);
        if (!envUint("QWEN4EXP_SERVE_MAX_CONCURRENT", 64, &v)) return a04::kExitInvalidUsage;
        if (v != 0) cfg.max_concurrent = static_cast<std::uint32_t>(v);
        if (!envUint("QWEN4EXP_SERVE_MAX_BODY", 64u * 1024u * 1024u, &v))
            return a04::kExitInvalidUsage;
        if (v != 0) cfg.max_body_bytes = static_cast<std::size_t>(v);
    }
    // J-wire：前缀开关（默认 0 = 关：serve 完全不调前缀/驱逐 API，行为与 J05 相同）。
    {
        auto envSwitch = [](const char* name, bool* out) -> bool {
            *out = false;
            const char* v = std::getenv(name);
            if (v == nullptr || v[0] == '\0') return true;
            if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
                std::strcmp(v, "off") == 0) {
                return true;
            }
            if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
                std::strcmp(v, "on") == 0) {
                *out = true;
                return true;
            }
            std::fprintf(stderr, "a04 serve: %s 非法值: '%s'（应为 0 或 1）\n", name, v);
            return false;
        };
        if (!envSwitch("QWEN4EXP_PREFIX", &cfg.prefix_enabled)) return a04::kExitInvalidUsage;
        if (rt::forceBaselineEnabled()) cfg.prefix_enabled = false;  // K04 强制基线：前缀关闭
        if (const char* dom = std::getenv("QWEN4EXP_PREFIX_DOMAIN")) {
            cfg.prefix_default_domain = dom;
            if (cfg.prefix_default_domain.size() > engine::kQwen4expPrefixFingerprintMaxBytes ||
                cfg.prefix_default_domain.find('\0') != std::string::npos) {
                std::fprintf(stderr,
                             "a04 serve: QWEN4EXP_PREFIX_DOMAIN 非法（须 <= 256 字节且无 NUL）\n");
                return a04::kExitInvalidUsage;
            }
        }
        if (cfg.prefix_enabled) {
            // J02 契约：检查点续起只支持分页会话（QWEN4EXP_PAGED=1）；不静默退化，启动即报。
            bool paged = false;
            if (!envSwitch("QWEN4EXP_PAGED", &paged)) return a04::kExitInvalidUsage;
            if (!paged) {
                std::fprintf(stderr,
                             "a04 serve: QWEN4EXP_PREFIX=1 需要 QWEN4EXP_PAGED=1"
                             "（J02 前缀续起只支持分页会话）\n");
                return a04::kExitInvalidUsage;
            }
        }
    }

    for (int i = 2; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto need = [&](std::string* dst, const char* name) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "a04 serve: 选项 %s 缺参数\n", name);
                return false;
            }
            *dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model") {
            if (!need(&modelDir, "--model")) return a04::kExitInvalidUsage;
        } else if (a == "--spec") {
            if (!need(&specPath, "--spec")) return a04::kExitInvalidUsage;
        } else if (a == "--port") {
            if (!need(&val, "--port")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v < 0 || v > 65535) {
                std::fprintf(stderr, "a04 serve: --port 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            cfg.port = static_cast<std::uint16_t>(v);
            portSet = true;
        } else if (a == "--max-ctx") {
            if (!need(&val, "--max-ctx")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v <= 0 || v > (1 << 24)) {
                std::fprintf(stderr, "a04 serve: --max-ctx 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            cfg.max_ctx = static_cast<std::uint32_t>(v);
        } else if (a == "--workers") {
            if (!need(&val, "--workers")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v < 1 || v > 64) {
                std::fprintf(stderr, "a04 serve: --workers 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            cfg.workers = static_cast<std::uint32_t>(v);
        } else if (a == "--max-queue") {
            if (!need(&val, "--max-queue")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v < 1 || v > 64) {
                std::fprintf(stderr, "a04 serve: --max-queue 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            cfg.max_queue = static_cast<std::uint32_t>(v);
            maxQueueSet = true;
        } else if (a == "--max-concurrent") {
            if (!need(&val, "--max-concurrent")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v < 1 || v > 64) {
                std::fprintf(stderr, "a04 serve: --max-concurrent 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            cfg.max_concurrent = static_cast<std::uint32_t>(v);
            maxConcurrentSet = true;
        } else if (a == "--eos-id") {
            if (!need(&val, "--eos-id")) return a04::kExitInvalidUsage;
            std::int64_t v = 0;
            if (!parseI64(val, &v) || v < 0) {
                std::fprintf(stderr, "a04 serve: --eos-id 非法: '%s'\n", val.c_str());
                return a04::kExitInvalidUsage;
            }
            eosId = v;
        } else if (a.rfind("--overmem-", 0) == 0) {
            // VC04 五入口统一参数面：显式模式 / 预算 / 来源（architecture.md:51；
            // 解析语义对齐 ws-va02/vc04/vc04_source_selection，拒绝码一致）。只收集
            // 原始值，统一在下方解析（默认全内存 = 完全没带超内存参数）。
            std::string* dst = nullptr;
            const char* name = "";
            if (a == "--overmem-mode") { dst = &ovMode; name = "--overmem-mode"; }
            else if (a == "--overmem-budget") { dst = &ovBudget; name = "--overmem-budget"; }
            else if (a == "--overmem-source") { dst = &ovSource; name = "--overmem-source"; }
            if (dst == nullptr) {
                std::fprintf(stderr, "a04 serve: 未知选项 '%.*s'\n",
                             static_cast<int>(a.size()), a.data());
                return a04::kExitInvalidUsage;
            }
            if (!need(dst, name)) return a04::kExitInvalidUsage;
            ovPresent = true;
        } else if (a == "--help" || a == "-h") {
            printServeUsage(argv[0]);
            return a04::kExitOk;
        } else {
            std::fprintf(stderr, "a04 serve: 未知选项 '%.*s'\n", static_cast<int>(a.size()),
                         a.data());
            return a04::kExitInvalidUsage;
        }
    }
    (void)portSet;
    if (modelDir.empty()) {
        std::fprintf(stderr, "a04 serve: 缺少 --model\n");
        return a04::kExitInvalidUsage;
    }
    std::error_code ec;
    if (!fs::is_directory(modelDir, ec) || ec) {
        std::fprintf(stderr, "a04 serve: --model 不是目录: %s\n", modelDir.c_str());
        return a04::kExitInvalidUsage;
    }
    if (specPath.empty()) specPath = (fs::path(modelDir) / "spec.json").string();
    if (!fs::is_regular_file(specPath, ec) || ec) {
        std::fprintf(stderr, "a04 serve: spec.json 不存在: %s\n", specPath.c_str());
        return a04::kExitInvalidUsage;
    }
    // 启动就绪校验（J04 §11 N9）：调度器开关 env 非法值启动即报，不等第一个请求。
    {
        bool on = false;
        const engine::HybridStatus envSt = engine::qwen4exp_scheduler_enabled(&on, "j05.serve");
        if (!envSt.ok()) {
            std::fprintf(stderr, "a04 serve: %s: %s\n", envSt.object.c_str(),
                         envSt.message.c_str());
            return a04::kExitInvalidUsage;
        }
    }

    // plan
    engine::Qwen4expPlan plan;
    const engine::Qwen4expPlanStatus pst = engine::Qwen4expPlan::load(specPath, plan);
    if (!pst.ok()) {
        std::fprintf(stderr, "a04 serve: spec 加载失败 [%s] %s: %s\n",
                     engine::to_string(pst.code), pst.object.c_str(), pst.message.c_str());
        return a04::kExitRuntimeError;
    }
    const engine::Qwen4expHparams& hp = plan.hparams();
    if (!hp.model_label.empty()) cfg.model_id = hp.model_label;
    if (eosId < 0) eosId = hp.eos_id;

    // J-wire：前缀指纹（J02 N1；构造见 src/qwen4exp_prefix_fp.hpp）。model = spec.json 原文
    // MD5（与 H07 tune 表 fingerprint.spec_md5 同源）；templ = 固定要素清单（chat 模板 /
    // tokenizer / BOS·EOS / PLE n-gram / KV·indexer dtype）。
    if (cfg.prefix_enabled) {
        std::ifstream sf(specPath, std::ios::binary);
        std::ostringstream ss;
        if (sf) ss << sf.rdbuf();
        const std::string specBytes = ss.str();
        if (specBytes.empty()) {
            std::fprintf(stderr, "a04 serve: 读取 spec 失败（前缀 model 指纹）: %s\n",
                         specPath.c_str());
            return a04::kExitRuntimeError;
        }
        cfg.prefix_model = prefix_model_fingerprint_from_spec(specBytes);
        cfg.prefix_templ = prefix_templ_fingerprint(hp, cfg.eos_id);
    }

    // ---- K04 autotune：场景 → 配置（仅 QWEN4EXP_AUTOTUNE=1；默认不读表/不写 env/不改 /health）----
    ServeAutotuneState autotune;
    autotune.enabled = engine::autotuneEnvFlag(engine::kAutotuneEnableEnv);
    const bool forceBaseline = rt::forceBaselineEnabled();
    if (autotune.enabled) {
        autotune.force_baseline = forceBaseline;
        const std::string repoRoot = K04_REPO_ROOT;
        if (!forceBaseline) {
            // 表路径：env QWEN4EXP_SCENARIO_TABLE 优先，否则仓库内 engine/qwen4exp_scenario_table.json。
            std::string tablePath = repoRoot + "/" + engine::kAutotuneTableRelPath;
            if (const char* p = std::getenv(engine::kAutotuneTableEnv)) {
                if (p[0] != '\0') tablePath = p;
            }
            std::string terr;
            if (!engine::loadAutotuneTable(tablePath, autotune.table, &terr)) {
                std::fprintf(stderr, "a04 serve: autotune 场景表拒载: %s\n", terr.c_str());
                return a04::kExitInvalidUsage;
            }
            // 联合指纹：spec md5（与 H07 tune 表同源）+ model_label + tune 表文件 md5。
            std::string ferr;
            if (!engine::tuneFileMd5(specPath, &autotune.actual.specMd5, &ferr)) {
                std::fprintf(stderr,
                             "a04 serve: autotune 警告: 读 spec 指纹失败（%s）→ 联合指纹失配 → 强制基线\n",
                             ferr.c_str());
                autotune.actual.specMd5.clear();
            }
            std::string tuneTablePath = repoRoot + "/" + engine::kAutotuneTuneTableRelPath;
            if (const char* p = std::getenv(engine::kAutotuneTuneTableEnv)) {
                if (p[0] != '\0') tuneTablePath = p;
            }
            if (!engine::tuneFileMd5(tuneTablePath, &autotune.actual.tuneTableMd5, &ferr)) {
                std::fprintf(stderr,
                             "a04 serve: autotune 警告: 读 tune 表指纹失败（%s）→ 联合指纹失配 → 强制基线\n",
                             ferr.c_str());
                autotune.actual.tuneTableMd5.clear();
            }
            autotune.actual.model = hp.model_label;
        }
        autotune.explicit_env = autotuneExplicitEnvSnapshot();
        if (maxConcurrentSet) {
            autotune.explicit_env["QWEN4EXP_SERVE_MAX_CONCURRENT"] = std::to_string(cfg.max_concurrent);
        }
        if (maxQueueSet) {
            autotune.explicit_env["QWEN4EXP_SERVE_MAX_QUEUE"] = std::to_string(cfg.max_queue);
        }
        autotune.quota_bytes = serveQuotaBytes();
        engine::AutotuneObservation o0;
        o0.first_request_completed = false;  // 冷启动：权重加载后首个请求尚未完成
        o0.pool_live_bytes = 0;
        o0.quota_bytes = autotune.quota_bytes;
        o0.load1 = serveLoad1();
        const engine::AutotuneDecision d0 = engine::autotuneDecide(
            autotune.table, autotune.actual, o0, autotune.explicit_env, forceBaseline);
        std::string aerr;
        if (!engine::autotuneApplyEnv(d0, &aerr)) {
            std::fprintf(stderr, "a04 serve: autotune 应用环境失败: %s\n", aerr.c_str());
            return a04::kExitRuntimeError;
        }
        autotuneResetH03Cache();
        if (d0.sourceOf("QWEN4EXP_SERVE_MAX_CONCURRENT") != engine::AutotuneSource::Explicit) {
            cfg.max_concurrent = d0.config.max_concurrent;
        }
        if (d0.sourceOf("QWEN4EXP_SERVE_MAX_QUEUE") != engine::AutotuneSource::Explicit) {
            cfg.max_queue = d0.config.max_queue;
        }
        autotune.applied_max_concurrent = cfg.max_concurrent;
        autotune.applied_max_queue = cfg.max_queue;
        autotune.applied_j03_evict = d0.config.j03_evict;
        autotune.applied_j03_pressure = d0.config.j03_pressure;
        autotune.last_load_high = d0.scenario.load == engine::AutotuneLoad::High;
        autotune.decisions = 1;
        autotune.last_scenario_key = d0.scenario_key;
        autotune.current_json = engine::autotuneDecisionJson(d0, 1);
        autotune.history.push_back(engine::autotuneDecisionBriefJson(d0, 1));
        std::fprintf(stderr,
                     "a04 serve: autotune decision seq=1 scenario=%s profile=%s combo=%s "
                     "repairs=%zu reason=%s\n",
                     d0.scenario_key.c_str(), d0.profile.c_str(),
                     engine::tuneComboName(d0.config.combo).c_str(), d0.repairs.size(),
                     d0.reason.c_str());
    }

    // 分词器（与 generate-qwen4exp 同口径：QWEN4EXP_TOK_MODEL 优先，否则逐分片尝试）
    auto tokenizer = std::make_shared<tok::Tokenizer>();
    {
        std::string tokErr;
        bool loaded = false;
        if (const char* env = std::getenv("QWEN4EXP_TOK_MODEL")) {
            if (env[0] != '\0') loaded = tok::Tokenizer::loadFromGguf(env, *tokenizer, &tokErr);
        }
        if (!loaded) {
            for (const auto& shard : hp.shards) {
                const std::string path = (fs::path(modelDir) / shard.name).string();
                if (tok::Tokenizer::loadFromGguf(path, *tokenizer, &tokErr)) {
                    loaded = true;
                    break;
                }
            }
        }
        if (!loaded) {
            std::fprintf(stderr, "a04 serve: 分词器加载失败: %s\n", tokErr.c_str());
            return a04::kExitRuntimeError;
        }
    }
    TokenizerHooks hooks;
    hooks.encode = [tokenizer](const std::string& text, std::vector<std::int32_t>* ids,
                               std::string* error) {
        return tokenizer->encode(text, *ids, error, true, false);
    };
    hooks.decode = [tokenizer](std::int32_t id, std::string* bytes, std::string* error) {
        return tokenizer->decodeToken(id, *bytes, error);
    };

    // ---- VC04：五入口参数面解析 + 加载前预检（architecture.md §2.1/§3.3）----
    // 服务实例固定权重模式，预检必须在 load_qwen4exp_weights 之前完成（不能等
    // 首个 HTTP 请求才跳过整组加载）。默认全内存路径（未带 --overmem-*）解析
    // 直接通过、行为逐位不变。
    const engine::OverMemRequest* ovReq = nullptr;
    engine::OverMemRequest ovReqStorage;
    engine::OverMemReservationLedger ovReserve;
    std::vector<std::pair<std::string, std::string>> ovKv;
    if (ovPresent) {
        if (!ovMode.empty()) ovKv.emplace_back("overmem-mode", ovMode);
        if (!ovBudget.empty()) ovKv.emplace_back("overmem-budget", ovBudget);
        if (!ovSource.empty()) ovKv.emplace_back("overmem-source", ovSource);
        const engine::OverMemParseResult ovp = engine::overmem_parse_request(ovKv);
        if (!ovp.success) {
            std::fprintf(stderr, "a04 serve: 超内存参数拒绝 [%s] %s\n", ovp.code.c_str(),
                         ovp.message.c_str());
            return a04::kExitInvalidUsage;
        }
        if (ovp.is_overmem) {
            // 来源授权接缝：has_valid_source = 计划确有路由专家（索引构建的
            // 接缝；VC01 卡落地逐块核对）。显式来源合法但无授权 → 预检拒绝。
            const bool hasValidSource = hp.n_expert > 0;
            const engine::OverMemPrecheckInput pci{&ovp.request, hp.n_expert,
                                                   hasValidSource};
            const engine::OverMemPrecheckResult pcr = engine::overmem_precheck_load(pci);
            if (!pcr.ok) {
                std::fprintf(stderr, "a04 serve: 超内存预检拒绝 [%s] %s\n", pcr.code.c_str(),
                             pcr.message.c_str());
                return a04::kExitInvalidUsage;
            }
            ovReqStorage = ovp.request;
            ovReq = &ovReqStorage;
            // 命令行 --overmem-budget → 守卫准入 B_cap（预算维度接线；未给则保持 -1）。
            engine::overmem_set_cli_budget(engine::overmem_budget_bytes(ovReqStorage.budget));
            std::fprintf(stderr,
                         "a04 serve: overmem mode=%s budget=%s source=%s\n",
                         ovReqStorage.mode.c_str(), ovReqStorage.budget.c_str(),
                         ovReqStorage.has_source ? ovReqStorage.source.c_str() : "(default)");
        }
    }

    // 设备 / 运行时
    rt::Device device;
    if (!device.available()) {
        std::fprintf(stderr, "a04 serve: 设备不可用: %s\n", device.reason().c_str());
        return a04::kExitTestFailure;
    }
    rt::BufferPool pool(device);
    rt::PipelineCache cache(device);
    rt::QueueSet queues(device, pool);
    engine::Qwen4expWeights weights;
    // 批1 接入面骨架：load 期构造槽位池（overmem 开时；共享所有权，会话只接线不复制）
    // 与预算出参（load 期反算 N，execute 期复核用）；load 成功后注入 Server。
    engine::OverMemSlotBudget slotBudget;
    std::vector<std::unique_ptr<rt::VESlotPool>> slotPools;  // load 期建池（unique_ptr 拥有）

    // 先监听（/health 报 loading，其余 503），权重加载一次常驻。
    cfg.start_ready = false;
    Server server(cache, queues, pool, plan, weights, cfg, std::move(hooks));
    std::string startErr;
    if (!server.start(&startErr)) {
        std::fprintf(stderr, "a04 serve: 启动失败: %s\n", startErr.c_str());
        return a04::kExitRuntimeError;
    }
    ::signal(SIGINT, handleServeSignal);
    ::signal(SIGTERM, handleServeSignal);
    g_serve_stop = 0;
    if (autotune.enabled) server.setAutotuneStatus(autotuneStatusJson(autotune));
    std::fprintf(stderr, "a04 serve: listening on http://%s:%u (model=%s max_ctx=%u)\n",
                 server.boundHost().c_str(), static_cast<unsigned>(server.port()),
                 cfg.model_id.c_str(), cfg.max_ctx);

    // VC04：overmem 未请求时传 (nullptr, nullptr) 回到原 5 参重载路径（off
    // 逐位不变走到实际调用点）。
    engine::HybridStatus st =
        engine::load_qwen4exp_weights(pool, plan, modelDir, weights, "j05.serve", ovReq,
                                      ovReq != nullptr ? &ovReserve : nullptr,
                                      ovReq != nullptr ? &slotPools : nullptr,
                                      ovReq != nullptr ? &slotBudget : nullptr,
                                      cfg.max_ctx);  // B2：load 期按配置（max_ctx）保守估算 S_state/R_inflight
    if (!st.ok()) {
        const std::string detail = std::string("[") + engine::to_string(st.code) + "] " +
                                   st.message;
        server.setReady(false, detail);
        std::fprintf(stderr, "a04 serve: 权重加载失败: %s\n", detail.c_str());
        server.stop();
        return (st.code == engine::HybridCode::SpecError || st.code == engine::HybridCode::IoError)
                   ? a04::kExitRuntimeError
                   : a04::kExitTestFailure;
    }
    // 批1：H06 grouped 与超内存槽位路径互斥（未知④）——不支持的组合显式拒绝（不静默
    // 二选一）。只在 overmem 开时检查；off 路径不检查、逐位不变。
    if (ovReq != nullptr) {
        std::string conflictCode, conflictMsg;
        if (engine::qwen4exp_overmem_h06_conflict(true, &conflictCode, &conflictMsg)) {
            std::fprintf(stderr, "a04 serve: %s: %s\n", conflictCode.c_str(), conflictMsg.c_str());
            server.setReady(false, conflictCode);
            server.stop();
            return a04::kExitInvalidUsage;
        }
    }
    // 批1 接线：load 成功后把池与预算出参注入 Server（每请求会话接线 / execute 期复核）。
    server.inject_shared_slot_pools(std::move(slotPools));
    server.inject_slot_budget(slotBudget);
    server.set_session_budget(server.shared_slot_budget_ref());
    server.setReady(true, "weights loaded");
    std::fprintf(stderr, "a04 serve: ready (%s, %llu bytes weights)\n", cfg.model_id.c_str(),
                 static_cast<unsigned long long>(weights.total_weight_bytes));

    // VH01 件3：装载成功后落超内存证据（型号/权重净字节/物理内存/是否超出）。阈值真机
    // 由用户启动再定（architecture.md:371 / local.md:58），本处阈值未定 → exceeds=n/a、
    // 结构留位；overmem 未开启（默认全内存路径）也照落证据，只是阈值未定。物理内存取
    // 本机 sysctl hw.memsize 实测口径（137GB）。
    {
        const engine::VH01OvermemEvidence ev = engine::vh01MakeOvermemEvidence(
            plan.hparams().model_label, weights.total_weight_bytes,
            engine::vh01PhysicalMemoryBytes(), /*threshold_bytes=*/0);
        std::fprintf(stderr, "a04 serve: %s\n", engine::vh01FormatOvermemEvidence(ev).c_str());
    }

    auto autotune_last_eval = std::chrono::steady_clock::now();
    while (!g_serve_stop && server.running()) {
        ::usleep(50 * 1000);
        if (!autotune.enabled) continue;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::milliseconds>(now - autotune_last_eval).count() <
            200) {
            continue;
        }
        autotune_last_eval = now;
        engine::AutotuneObservation o;
        o.first_request_completed = server.jobsCompleted() > 0;  // 首个请求完成 → 热态
        o.pool_live_bytes = static_cast<std::uint64_t>(pool.stats().liveBytes);
        o.quota_bytes = autotune.quota_bytes;
        double load1 = serveLoad1();
        // load 档 10% 回落迟滞：已在 high 时 load1 需跌破 0.9×load_high 才回 low，避免阈值抖动。
        const double lh = autotune.table.thresholds.load_high;
        if (autotune.last_load_high) {
            if (load1 > lh * 0.9) load1 = lh;
        } else if (load1 < lh) {
            load1 = 0.0;
        }
        o.load1 = load1;
        const engine::AutotuneDecision d = engine::autotuneDecide(
            autotune.table, autotune.actual, o, autotune.explicit_env, autotune.force_baseline);
        autotune.last_load_high = d.scenario.load == engine::AutotuneLoad::High;
        if (d.scenario_key != autotune.last_scenario_key) {
            // 新场景决策：立刻记录（/health + 日志），env 层应用挂起等空闲（见下）。
            ++autotune.decisions;
            autotune.last_scenario_key = d.scenario_key;
            autotune.pending = d;
            autotune.has_pending = true;
            autotune.current_json = engine::autotuneDecisionJson(d, autotune.decisions);
            autotune.history.push_back(engine::autotuneDecisionBriefJson(d, autotune.decisions));
            while (autotune.history.size() > 8) autotune.history.pop_front();
            std::fprintf(stderr,
                         "a04 serve: autotune decision seq=%llu scenario=%s profile=%s combo=%s "
                         "repairs=%zu reason=%s\n",
                         static_cast<unsigned long long>(autotune.decisions),
                         d.scenario_key.c_str(), d.profile.c_str(),
                         engine::tuneComboName(d.config.combo).c_str(), d.repairs.size(),
                         d.reason.c_str());
        }
        // env 层开关只在无活动请求时重写：setenv 与在途请求的 getenv 不并发、且不会在请求中途
        // 换组合（H03 开关缓存随写入复位）。有活动请求时挂起，空闲后应用。
        if (autotune.has_pending && server.activeRequests() == 0) {
            std::string aerr;
            if (!engine::autotuneApplyEnv(autotune.pending, &aerr)) {
                std::fprintf(stderr, "a04 serve: autotune 应用环境失败: %s\n", aerr.c_str());
            } else {
                autotuneResetH03Cache();
                autotune.has_pending = false;
                std::fprintf(stderr,
                             "a04 serve: autotune applied seq=%llu scenario=%s combo=%s (idle)\n",
                             static_cast<unsigned long long>(autotune.decisions),
                             autotune.pending.scenario_key.c_str(),
                             engine::tuneComboName(autotune.pending.config.combo).c_str());
            }
        }
        server.setAutotuneStatus(autotuneStatusJson(autotune));
    }
    std::fprintf(stderr, "a04 serve: shutting down (stop accepting, cancel active, drain)\n");
    server.stop();
    engine::release_qwen4exp_weights(pool, &weights);
    return a04::kExitOk;
}

}  // namespace serve
}  // namespace a04
