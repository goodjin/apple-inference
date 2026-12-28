// engine/qwen4exp_storage.cpp —— 批4：真实存储读取器 + 超内存同步按需读段几何/校验表。
#include "qwen4exp_storage.hpp"

#include "qwen4exp_overmem.hpp"  // overmem_compute_segment_address（段地址单一来源）

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>

namespace engine {

// ---------------------------------------------------------------------------
// 段地址换算（已审公式，单一来源；批4 从 qwen4exp.cpp 迁入，与真实存储读取器同址）
// ---------------------------------------------------------------------------

bool overmem_compute_segment_address(const engine::OverMemShardSource& shard, std::uint64_t relative_offset,
                                     std::uint64_t nbytes, engine::OverMemSegmentAddress* out,
                                     engine::OverMemAddrCode* addr_code) {
    // 对齐 compute_data_base（source.py:275-294）：未声明或 0 → 默认 32；
    // >1MiB 拒绝；base = ceil(header_end / alignment) * alignment。
    std::uint64_t alignment = shard.alignment;
    if (alignment == 0) alignment = kOverMemDefaultAlignment;
    if (alignment > kOverMemMaxAlignment) {
        if (addr_code) *addr_code = engine::OverMemAddrCode::AlignmentTooLarge;
        return false;
    }
    // 与 C++ openShard 同口径（先算 base 再比 file_size，不额外加 header_end 守卫）。
    const std::uint64_t base =
        ((shard.header_end + alignment - 1) / alignment) * alignment;
    if (base > shard.file_size) {
        if (addr_code) *addr_code = engine::OverMemAddrCode::DataBaseOverFileSize;
        return false;
    }
    // 相对偏移 / 段长为无符号；负值经无符号回绕由后续越界/溢出比较兜住
    // （对齐 Python 的拒绝语义，不静默环绕）。
    if (relative_offset > shard.file_size - base) {
        if (addr_code) *addr_code = engine::OverMemAddrCode::AddressOverflow;
        return false;
    }
    const std::uint64_t absolute_start = base + relative_offset;
    if (nbytes > shard.file_size - absolute_start) {
        if (addr_code) *addr_code = engine::OverMemAddrCode::SegmentEndOverFileSize;
        return false;
    }
    if (out != nullptr) {
        out->shard_id = shard.shard_id;
        out->data_base = base;
        out->offset = relative_offset;
        out->absolute_start = absolute_start;
        out->absolute_end = absolute_start + nbytes;
        out->nbytes = nbytes;
    }
    return true;
}

// rt::VESlotPool 段地址换算的注入实现（硬前置②）：把引擎 overmem_compute_segment_
// address（与 openShard 同口径的段地址算法）适配成 rt::VESegmentAddressFn，注入固定
// 槽位池，使槽位池段地址换算单一来源在本函数、不另造地址算法。addr_code 用 int 透传
// OverMemAddrCode（同枚举值，rt 侧不依赖引擎头）。
bool overmem_segment_address_trampoline(const rt::VEShardSource& shard, std::uint64_t relative_offset,
                                        std::uint64_t nbytes, rt::VESegmentAddress* out,
                                        int* addr_code) {
    OverMemShardSource s;
    s.shard_id = shard.shard_id;
    s.header_end = shard.header_end;
    s.alignment = shard.alignment;
    s.file_size = shard.file_size;
    OverMemSegmentAddress r;
    OverMemAddrCode code{};  // 零初始化 = 无错误码（成功）；失败时由 overmem_compute_segment_address 填
    const bool ok = overmem_compute_segment_address(s, relative_offset, nbytes, &r, &code);
    if (out != nullptr) {
        out->shard_id = r.shard_id;
        out->data_base = r.data_base;
        out->offset = r.offset;
        out->absolute_start = r.absolute_start;
        out->absolute_end = r.absolute_end;
        out->nbytes = r.nbytes;
    }
    if (addr_code != nullptr) *addr_code = static_cast<int>(code);
    return ok;
}

// ---------------------------------------------------------------------------
// 读错分类（复用 VD02 errpath 口径）
// ---------------------------------------------------------------------------

const char* to_string(StorageErrorKind kind) {
    switch (kind) {
        case StorageErrorKind::Ok: return "OK";
        case StorageErrorKind::Interrupted: return "INTERRUPTED";
        case StorageErrorKind::ShortRead: return "SHORT_READ";
        case StorageErrorKind::Eof: return "EOF";
        case StorageErrorKind::ChecksumMismatch: return "CHECKSUM_MISMATCH";
        case StorageErrorKind::OutOfRange: return "OUT_OF_RANGE";
        case StorageErrorKind::Misaligned: return "MISALIGNED";
        case StorageErrorKind::Truncated: return "TRUNCATED";
    }
    return "UNKNOWN";
}

bool storageErrorRetryable(StorageErrorKind kind) {
    // §11「存储读失败（I/O 错误、短读）→ 读已返回且确属可重试才重读一次；校验不符 →
    // 不再重试」：中断/短读可重试一次；EOF/校验错/越界/异常对齐/截断不可重试。
    return kind == StorageErrorKind::Interrupted || kind == StorageErrorKind::ShortRead;
}

bool storageErrorCorrupt(StorageErrorKind kind) {
    return kind == StorageErrorKind::ChecksumMismatch;
}

std::uint64_t storageFirstDiffByte(const void* actual, const void* expected,
                                   std::uint64_t length) {
    if (actual == nullptr || expected == nullptr) return length;
    const auto* a = static_cast<const std::uint8_t*>(actual);
    const auto* b = static_cast<const std::uint8_t*>(expected);
    for (std::uint64_t i = 0; i < length; ++i) {
        if (a[i] != b[i]) return i;
    }
    return length;
}

std::array<std::uint8_t, 32> storageSha256(const void* data, std::uint64_t length) {
    std::array<std::uint8_t, 32> out{};
    CC_SHA256(data, static_cast<CC_LONG>(length), out.data());
    return out;
}

std::string storageSha256Hex(const void* data, std::uint64_t length) {
    const std::array<std::uint8_t, 32> d = storageSha256(data, length);
    static const char* kHex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (std::uint8_t b : d) {
        s.push_back(kHex[b >> 4]);
        s.push_back(kHex[b & 0x0F]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// StorageReader
// ---------------------------------------------------------------------------

struct StorageReader::Impl {
    struct Shard {
        int fd = -1;
        std::string path;
        std::uint64_t file_size = 0;     // 打开时实际大小
        std::uint64_t declared = 0;      // 声明大小（0 = 不校验）
        bool nocache = false;            // F_NOCACHE 设置成功（绕页缓存）
        bool truncated = false;          // 实际 < 声明（截断）
        bool opened = false;
    };
    std::vector<Shard> shards;
    std::vector<Fault> faults;
    mutable std::mutex mu;
    std::uint64_t inflight = 0;
    std::uint64_t peak = 0;
    std::uint64_t reads = 0;
    std::uint64_t retries = 0;
    std::uint64_t bytes_read = 0;
};

StorageReader::StorageReader() : impl_(std::make_unique<Impl>()) {}
StorageReader::~StorageReader() { closeAll(); }

bool StorageReader::openShard(int shard_id, const StorageShardInfo& info, std::string* err) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (shard_id < 0) {
        if (err != nullptr) *err = "shard_id < 0";
        return false;
    }
    if (static_cast<std::size_t>(shard_id) < impl_->shards.size() &&
        impl_->shards[static_cast<std::size_t>(shard_id)].opened) {
        if (err != nullptr) *err = "shard already open";
        return false;
    }
    struct stat st{};
    if (::stat(info.path.c_str(), &st) != 0) {
        if (err != nullptr) *err = "stat failed: " + info.path + " (" + std::strerror(errno) + ")";
        return false;
    }
    const std::uint64_t actual = static_cast<std::uint64_t>(st.st_size);
    const int fd = ::open(info.path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err != nullptr) *err = "open failed: " + info.path + " (" + std::strerror(errno) + ")";
        return false;
    }
    // 绕页缓存：F_NOCACHE（macOS fcntl）。设置失败视为打开失败（不静默退回页缓存）。
    if (::fcntl(fd, F_NOCACHE, 1) != 0) {
        const int e = errno;
        ::close(fd);
        if (err != nullptr) {
            *err = "F_NOCACHE failed: " + info.path + " (" + std::strerror(e) + ")";
        }
        return false;
    }
    Impl::Shard s;
    s.fd = fd;
    s.path = info.path;
    s.file_size = actual;
    s.declared = info.expected_file_size;
    s.nocache = true;
    s.truncated = info.expected_file_size != 0 && actual < info.expected_file_size;
    s.opened = true;
    if (static_cast<std::size_t>(shard_id) >= impl_->shards.size()) {
        impl_->shards.resize(static_cast<std::size_t>(shard_id) + 1);
    }
    impl_->shards[static_cast<std::size_t>(shard_id)] = std::move(s);
    return true;
}

void StorageReader::closeAll() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (auto& s : impl_->shards) {
        if (s.fd >= 0) ::close(s.fd);
        s.fd = -1;
        s.opened = false;
    }
    impl_->shards.clear();
    impl_->inflight = 0;
}

bool StorageReader::opened(int shard_id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return shard_id >= 0 && static_cast<std::size_t>(shard_id) < impl_->shards.size() &&
           impl_->shards[static_cast<std::size_t>(shard_id)].opened;
}

bool StorageReader::nocacheEnabled(int shard_id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return shard_id >= 0 && static_cast<std::size_t>(shard_id) < impl_->shards.size() &&
           impl_->shards[static_cast<std::size_t>(shard_id)].nocache;
}

std::uint64_t StorageReader::shardFileSize(int shard_id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (shard_id < 0 || static_cast<std::size_t>(shard_id) >= impl_->shards.size()) return 0;
    return impl_->shards[static_cast<std::size_t>(shard_id)].file_size;
}

std::uint64_t StorageReader::shardDeclaredFileSize(int shard_id) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (shard_id < 0 || static_cast<std::size_t>(shard_id) >= impl_->shards.size()) return 0;
    return impl_->shards[static_cast<std::size_t>(shard_id)].declared;
}

void StorageReader::resetTransferCounters() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->inflight = 0;
    impl_->peak = 0;
    impl_->reads = 0;
    impl_->retries = 0;
    impl_->bytes_read = 0;
}

void StorageReader::holdInflightBytes(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->inflight += bytes;
    impl_->peak = std::max(impl_->peak, impl_->inflight);
}
void StorageReader::releaseInflightBytes(std::uint64_t bytes) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->inflight = impl_->inflight >= bytes ? impl_->inflight - bytes : 0;
}
std::uint64_t StorageReader::inflightBytes() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->inflight;
}
std::uint64_t StorageReader::peakInflightBytes() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->peak;
}
std::uint64_t StorageReader::totalReads() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->reads;
}
std::uint64_t StorageReader::totalRetries() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->retries;
}
std::uint64_t StorageReader::totalBytesRead() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->bytes_read;
}

void StorageReader::injectFaultForTest(const Fault& fault) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    Fault f = fault;
    if (f.times == 0) f.times = std::numeric_limits<std::uint32_t>::max();
    impl_->faults.push_back(f);
}

void StorageReader::clearFaultsForTest() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->faults.clear();
}

StorageReadResult StorageReader::readSegment(const StorageReadRequest& req, void* dst) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    StorageReadResult res;
    res.shard_id = req.shard_id;
    res.offset = req.offset;
    res.length = req.length;
    res.layer = req.layer;
    res.expert = req.expert;
    res.seg = req.seg;

    auto fmt = [&](StorageErrorKind kind, const std::string& detail) -> std::string {
        std::string m = "storage read failed [";
        m += to_string(kind);
        m += "] layer=" + std::to_string(req.layer) + " expert=" + std::to_string(req.expert) +
             " seg=" + std::to_string(req.seg) + " shard=" + std::to_string(req.shard_id) +
             " offset=" + std::to_string(req.offset) + " length=" + std::to_string(req.length);
        if (res.first_diff_byte != ~static_cast<std::uint64_t>(0)) {
            m += " first_diff_byte=" + std::to_string(res.first_diff_byte);
        }
        if (!detail.empty()) m += " (" + detail + ")";
        return m;
    };

    // ---- 前置边界检查（不碰 I/O；确定性拒绝，不重试）----
    const bool shard_ok = req.shard_id >= 0 &&
                          static_cast<std::size_t>(req.shard_id) < impl_->shards.size() &&
                          impl_->shards[static_cast<std::size_t>(req.shard_id)].opened;
    if (!shard_ok) {
        res.kind = StorageErrorKind::OutOfRange;
        res.attempts = 0;
        res.message = fmt(res.kind, "shard not open");
        return res;
    }
    const Impl::Shard& sh = impl_->shards[static_cast<std::size_t>(req.shard_id)];
    if (sh.truncated) {
        res.kind = StorageErrorKind::Truncated;
        res.attempts = 1;
        res.message = fmt(res.kind, "file size " + std::to_string(sh.file_size) +
                                        " < declared " + std::to_string(sh.declared));
        return res;
    }
    if (dst == nullptr || req.length == 0) {
        res.kind = StorageErrorKind::Misaligned;
        res.attempts = 1;
        res.message = fmt(res.kind, dst == nullptr ? "destination is null" : "zero length");
        return res;
    }
    if (req.row_stride != 0 && (req.length % req.row_stride) != 0) {
        res.kind = StorageErrorKind::Misaligned;
        res.attempts = 1;
        res.message = fmt(res.kind, "length " + std::to_string(req.length) +
                                        " not a multiple of row_stride " +
                                        std::to_string(req.row_stride));
        return res;
    }
    if (req.offset > std::numeric_limits<std::uint64_t>::max() - req.length ||
        req.offset + req.length > sh.file_size) {
        res.kind = StorageErrorKind::OutOfRange;
        res.attempts = 1;
        res.message = fmt(res.kind, "offset+length exceeds file size " +
                                        std::to_string(sh.file_size));
        return res;
    }

    const std::uint64_t account = req.account_bytes != 0 ? req.account_bytes : req.length;
    impl_->reads += 1;

    for (std::uint32_t attempt = 1; attempt <= kStorageMaxRetry + 1u; ++attempt) {
        res.attempts = attempt;
        if (attempt > 1) impl_->retries += 1;
        // 在途读字节（R_inflight）：本次尝试读期间 +account，结束立刻 -account。
        if (req.count_inflight) {
            impl_->inflight += account;
            impl_->peak = std::max(impl_->peak, impl_->inflight);
        }
        struct InflightGuard {
            Impl* impl;
            std::uint64_t bytes;
            bool active;
            ~InflightGuard() {
                if (active) impl->inflight -= bytes;
            }
        } guard{impl_.get(), account, req.count_inflight};

        StorageErrorKind kind = StorageErrorKind::Ok;
        bool retry_override = true;
        std::string detail;

        // 测试注入（匹配 shard+offset+length）。
        Fault* matched = nullptr;
        for (Fault& f : impl_->faults) {
            if (f.times == 0) continue;
            if (f.shard_id == req.shard_id && f.offset == req.offset && f.length == req.length) {
                matched = &f;
                break;
            }
        }
        const StorageErrorKind fk =
            matched != nullptr ? matched->kind : StorageErrorKind::Ok;
        if (matched != nullptr && matched->times != std::numeric_limits<std::uint32_t>::max()) {
            matched->times -= 1;
        }
        if (fk == StorageErrorKind::Interrupted) {
            kind = StorageErrorKind::Interrupted;
            retry_override = matched->retryable;
            detail = "injected interrupt";
            res.retryable = retry_override;
        } else if (fk == StorageErrorKind::ShortRead) {
            // 实读部分字节（便于诊断/首差），按短读返回。
            const std::uint64_t want = req.length;
            std::uint64_t actual = matched->actual_bytes;
            if (actual == 0 || actual >= want) actual = want > 0 ? want - 1 : 0;
            std::uint64_t done = 0;
            while (done < actual) {
                const ssize_t n = ::pread(sh.fd, static_cast<std::uint8_t*>(dst) + done,
                                          static_cast<std::size_t>(actual - done),
                                          static_cast<off_t>(req.offset + done));
                if (n <= 0) break;
                done += static_cast<std::uint64_t>(n);
            }
            kind = StorageErrorKind::ShortRead;
            detail = "injected short read (actual " + std::to_string(done) + " < " +
                     std::to_string(want) + ")";
            res.retryable = true;
        } else if (fk == StorageErrorKind::Eof) {
            kind = StorageErrorKind::Eof;
            detail = "injected eof";
            res.retryable = false;
        } else if (fk == StorageErrorKind::ChecksumMismatch) {
            // 先真实读出字节，再按校验不符处理（损坏不重试）。
            std::uint64_t done = 0;
            while (done < req.length) {
                const ssize_t n = ::pread(sh.fd, static_cast<std::uint8_t*>(dst) + done,
                                          static_cast<std::size_t>(req.length - done),
                                          static_cast<off_t>(req.offset + done));
                if (n <= 0) break;
                done += static_cast<std::uint64_t>(n);
            }
            kind = StorageErrorKind::ChecksumMismatch;
            detail = "injected checksum mismatch";
            res.retryable = false;
        } else if (fk == StorageErrorKind::OutOfRange || fk == StorageErrorKind::Misaligned ||
                   fk == StorageErrorKind::Truncated) {
            kind = fk;
            detail = "injected " + std::string(to_string(fk));
            res.retryable = false;
        } else {
            // 真实 pread（按偏移循环读满）。
            std::uint64_t done = 0;
            while (done < req.length) {
                const ssize_t n = ::pread(sh.fd, static_cast<std::uint8_t*>(dst) + done,
                                          static_cast<std::size_t>(req.length - done),
                                          static_cast<off_t>(req.offset + done));
                if (n < 0) {
                    if (errno == EINTR) {
                        kind = StorageErrorKind::Interrupted;
                        res.retryable = true;
                        detail = "pread EINTR";
                    } else {
                        kind = StorageErrorKind::Interrupted;
                        res.retryable = false;
                        detail = std::string("pread error: ") + std::strerror(errno);
                    }
                    break;
                }
                if (n == 0) {
                    if (done == 0) {
                        kind = StorageErrorKind::Eof;
                        res.retryable = false;
                        detail = "pread EOF at offset " + std::to_string(req.offset);
                    } else {
                        kind = StorageErrorKind::ShortRead;
                        res.retryable = true;
                        detail = "short read: " + std::to_string(done) + " < " +
                                 std::to_string(req.length);
                    }
                    break;
                }
                done += static_cast<std::uint64_t>(n);
            }
        }

        if (kind == StorageErrorKind::Ok && req.expected_sha256 != nullptr) {
            const std::array<std::uint8_t, 32> got = storageSha256(dst, req.length);
            if (std::memcmp(got.data(), req.expected_sha256, 32) != 0) {
                kind = StorageErrorKind::ChecksumMismatch;
                res.retryable = false;
                detail = "sha256 mismatch";
                if (req.reference != nullptr) {
                    res.first_diff_byte = storageFirstDiffByte(
                        dst, req.reference, req.length);
                }
            }
        }

        if (kind == StorageErrorKind::Ok) {
            res.kind = StorageErrorKind::Ok;
            res.retryable = false;
            res.retried = attempt > 1;
            impl_->bytes_read += req.length;
            res.message.clear();
            return res;
        }
        res.kind = kind;
        if (fk == StorageErrorKind::Ok) {
            res.retryable = storageErrorRetryable(kind);
        } else if (fk == StorageErrorKind::ChecksumMismatch) {
            res.retryable = false;
        }
        // 可重试且还没重读过 → 再试一次；损坏（校验不符）永不重试。
        if (attempt <= kStorageMaxRetry && res.retryable &&
            !storageErrorCorrupt(kind)) {
            continue;
        }
        res.retried = attempt > 1;
        res.message = fmt(kind, detail);
        return res;
    }
    res.retried = res.attempts > 1;
    res.message = fmt(res.kind, "retry exhausted");
    return res;
}

// ---------------------------------------------------------------------------
// OverMemStorage
// ---------------------------------------------------------------------------

namespace {

std::uint64_t alignUp32(std::uint64_t v) { return (v + 31ull) / 32ull * 32ull; }

}  // namespace

bool OverMemStorage::openShard(int shard_id, const StorageShardInfo& info, std::string* err) {
    return reader_.openShard(shard_id, info, err);
}

bool OverMemStorage::setLayerGeom(int layer, int seg, const OverMemExpertGeom& geom,
                                  std::string* err) {
    if (layer < 0 || seg < 0 || seg > 2) {
        if (err != nullptr) *err = "layer/seg 越界";
        return false;
    }
    const std::size_t idx = static_cast<std::size_t>(layer) * 3u + static_cast<std::size_t>(seg);
    if (idx >= geom_.size()) geom_.resize(idx + 1u);
    geom_[idx] = geom;
    if (geom.valid) {
        geom_[idx].seg_alloc_bytes =
            geom.seg_alloc_bytes != 0 ? geom.seg_alloc_bytes : alignUp32(geom.seg_bytes);
    }
    n_layer_ = std::max(n_layer_, layer + 1);
    return true;
}

const OverMemExpertGeom* OverMemStorage::layerGeom(int layer, int seg) const {
    if (layer < 0 || seg < 0 || seg > 2) return nullptr;
    const std::size_t idx = static_cast<std::size_t>(layer) * 3u + static_cast<std::size_t>(seg);
    if (idx >= geom_.size()) return nullptr;
    const OverMemExpertGeom& g = geom_[idx];
    return g.valid ? &g : nullptr;
}

bool OverMemStorage::hasLayerGeom(int layer) const {
    return layer >= 0 && layer < n_layer_ && layerGeom(layer, 0) != nullptr &&
           layerGeom(layer, 1) != nullptr && layerGeom(layer, 2) != nullptr;
}

bool OverMemStorage::setExpertCount(std::uint32_t n_expert) {
    if (n_expert == 0) return false;
    n_expert_ = n_expert;
    return true;
}

bool OverMemStorage::segmentAddress(int layer, std::uint32_t expert, int seg,
                                    std::uint64_t* abs_offset, std::uint64_t* length) const {
    const OverMemExpertGeom* g = layerGeom(layer, seg);
    if (g == nullptr) return false;
    if (n_expert_ != 0 && expert >= n_expert_) return false;
    if (g->seg_bytes == 0) return false;
    // 已审公式：relative = tensor_offset + e × seg_bytes；绝对地址经
    // overmem_compute_segment_address（与 openShard / 批2 槽位填充同一来源）换算。
    if (static_cast<std::uint64_t>(expert) >
        (std::numeric_limits<std::uint64_t>::max() - g->tensor_offset) / g->seg_bytes) {
        return false;
    }
    const std::uint64_t rel = g->tensor_offset +
                              static_cast<std::uint64_t>(expert) * g->seg_bytes;
    OverMemShardSource shard;
    shard.shard_id = g->shard_index;
    shard.header_end = g->header_end;
    shard.alignment = g->alignment;
    shard.file_size = g->file_size;
    OverMemSegmentAddress addr;
    OverMemAddrCode code = OverMemAddrCode::HeaderEndNegative;
    if (!overmem_compute_segment_address(shard, rel, g->seg_bytes, &addr, &code)) {
        return false;
    }
    if (abs_offset != nullptr) *abs_offset = addr.absolute_start;
    if (length != nullptr) *length = addr.nbytes;
    return true;
}

bool OverMemStorage::buildChecksumTable(int block_count, std::uint32_t n_expert,
                                        std::string* err) {
    if (block_count <= 0 || n_expert == 0) {
        if (err != nullptr) *err = "buildChecksumTable: block_count/n_expert 非法";
        return false;
    }
    n_layer_ = std::max(n_layer_, block_count);
    n_expert_ = n_expert;
    if (geom_.size() < static_cast<std::size_t>(block_count) * 3u) {
        geom_.resize(static_cast<std::size_t>(block_count) * 3u);
    }
    std::uint64_t max_seg = 1;
    for (int l = 0; l < block_count; ++l) {
        for (int seg = 0; seg < 3; ++seg) {
            const OverMemExpertGeom* g = layerGeom(l, seg);
            if (g == nullptr) {
                if (err != nullptr) {
                    *err = "buildChecksumTable: layer " + std::to_string(l) + " seg " +
                           std::to_string(seg) + " 缺段几何";
                }
                return false;
            }
            max_seg = std::max(max_seg, g->seg_bytes);
        }
    }
    checksums_.assign(static_cast<std::size_t>(block_count) *
                          static_cast<std::size_t>(n_expert) * 3u * 32u,
                      0);
    std::vector<std::uint8_t> scratch(static_cast<std::size_t>(max_seg));
    for (int l = 0; l < block_count; ++l) {
        for (std::uint32_t e = 0; e < n_expert; ++e) {
            for (int seg = 0; seg < 3; ++seg) {
                std::uint64_t off = 0, len = 0;
                if (!segmentAddress(l, e, seg, &off, &len)) {
                    if (err != nullptr) {
                        *err = "buildChecksumTable: layer " + std::to_string(l) + " expert " +
                               std::to_string(e) + " seg " + std::to_string(seg) +
                               " 段地址换算失败";
                    }
                    return false;
                }
                const OverMemExpertGeom* g = layerGeom(l, seg);
                StorageReadRequest req;
                req.shard_id = g->shard_index;
                req.offset = off;
                req.length = len;
                req.expected_sha256 = nullptr;  // 导入期：算出校验值本身
                req.row_stride = (g->row_stride != 0 && len % g->row_stride == 0) ? g->row_stride : 0;
                req.layer = static_cast<std::uint32_t>(l);
                req.expert = e;
                req.seg = static_cast<std::uint32_t>(seg);
                const StorageReadResult r = reader_.readSegment(req, scratch.data());
                if (!r.ok()) {
                    if (err != nullptr) *err = "buildChecksumTable: " + r.message;
                    return false;
                }
                const std::array<std::uint8_t, 32> h = storageSha256(scratch.data(), len);
                const std::size_t at =
                    ((static_cast<std::size_t>(l) * n_expert + e) * 3u +
                     static_cast<std::size_t>(seg)) * 32u;
                std::memcpy(&checksums_[at], h.data(), 32);
            }
        }
    }
    checksums_ready_ = true;
    reader_.resetTransferCounters();  // 运行期统计只反映执行期读
    return true;
}

const std::uint8_t* OverMemStorage::expectedChecksum(int layer, std::uint32_t expert,
                                                     int seg) const {
    if (!checksums_ready_ || layer < 0 || layer >= n_layer_ || seg < 0 || seg > 2 ||
        expert >= n_expert_) {
        return nullptr;
    }
    const std::size_t at =
        ((static_cast<std::size_t>(layer) * n_expert_ + expert) * 3u +
         static_cast<std::size_t>(seg)) * 32u;
    if (at + 32u > checksums_.size()) return nullptr;
    return &checksums_[at];
}

bool OverMemStorage::readExpertSegments(int layer, std::uint32_t expert, std::uint8_t* dst[3],
                                        std::uint64_t capacity[3], StorageReadResult* out,
                                        int* fail_seg, const std::uint8_t* const* reference,
                                        bool count_inflight) {
    for (int seg = 0; seg < 3; ++seg) {
        std::uint64_t off = 0, len = 0;
        if (!segmentAddress(layer, expert, seg, &off, &len)) {
            StorageReadResult r;
            r.kind = StorageErrorKind::OutOfRange;
            r.layer = static_cast<std::uint32_t>(layer);
            r.expert = expert;
            r.seg = static_cast<std::uint32_t>(seg);
            r.message = "段地址换算失败（越界或几何缺失）: layer=" + std::to_string(layer) +
                        " expert=" + std::to_string(expert) + " seg=" + std::to_string(seg);
            if (out != nullptr) *out = r;
            if (fail_seg != nullptr) *fail_seg = seg;
            return false;
        }
        const OverMemExpertGeom* g = layerGeom(layer, seg);
        const std::uint64_t cap = capacity != nullptr ? capacity[seg] : 0;
        if (dst == nullptr || dst[seg] == nullptr || cap < len || cap < g->seg_alloc_bytes) {
            StorageReadResult r;
            r.kind = StorageErrorKind::OutOfRange;
            r.shard_id = g->shard_index;
            r.offset = off;
            r.length = len;
            r.layer = static_cast<std::uint32_t>(layer);
            r.expert = expert;
            r.seg = static_cast<std::uint32_t>(seg);
            r.message = "目标缓冲容量不足: layer=" + std::to_string(layer) + " expert=" +
                        std::to_string(expert) + " seg=" + std::to_string(seg) + " cap=" +
                        std::to_string(cap) + " need=" + std::to_string(g->seg_alloc_bytes);
            if (out != nullptr) *out = r;
            if (fail_seg != nullptr) *fail_seg = seg;
            return false;
        }
        StorageReadRequest req;
        req.shard_id = g->shard_index;
        req.offset = off;
        req.length = len;
        req.expected_sha256 = expectedChecksum(layer, expert, seg);
        req.row_stride = (g->row_stride != 0 && len % g->row_stride == 0) ? g->row_stride : 0;
        req.account_bytes = g->seg_alloc_bytes;  // 与批2 逐槽位预留同口径
        req.count_inflight = count_inflight;
        req.reference = reference != nullptr ? reference[seg] : nullptr;
        req.layer = static_cast<std::uint32_t>(layer);
        req.expert = expert;
        req.seg = static_cast<std::uint32_t>(seg);
        const StorageReadResult r = reader_.readSegment(req, dst[seg]);
        if (!r.ok()) {
            if (out != nullptr) *out = r;
            if (fail_seg != nullptr) *fail_seg = seg;
            return false;
        }
    }
    if (out != nullptr) {
        StorageReadResult ok;
        ok.kind = StorageErrorKind::Ok;
        ok.layer = static_cast<std::uint32_t>(layer);
        ok.expert = expert;
        *out = ok;
    }
    if (fail_seg != nullptr) *fail_seg = -1;
    return true;
}

std::uint64_t OverMemStorage::layerExpertBytes(int layer) const {
    if (!hasLayerGeom(layer)) return 0;
    std::uint64_t total = 0;
    for (int seg = 0; seg < 3; ++seg) {
        const OverMemExpertGeom* g = layerGeom(layer, seg);
        total += g->seg_alloc_bytes != 0 ? g->seg_alloc_bytes : alignUp32(g->seg_bytes);
    }
    return total;
}

std::uint64_t OverMemStorage::layerWorkingSetBytes(int layer, std::uint32_t unique_experts) const {
    return static_cast<std::uint64_t>(unique_experts) * layerExpertBytes(layer);
}

std::uint64_t OverMemStorage::rInflightWorstCaseBytes() const {
    if (n_expert_ == 0) return 0;
    std::uint64_t worst = 0;
    for (int l = 0; l < n_layer_; ++l) {
        worst = std::max(worst, layerWorkingSetBytes(l, n_expert_));
    }
    return worst;
}

// ---------------------------------------------------------------------------
// runFfnBlock MoE 专家路径选择
// ---------------------------------------------------------------------------

const char* to_string(OverMemExpertPath path) {
    switch (path) {
        case OverMemExpertPath::FullMemory: return "full_memory";
        case OverMemExpertPath::SlotDispatch: return "slot_dispatch";
        case OverMemExpertPath::SyncRead: return "sync_read";
    }
    return "unknown";
}

OverMemExpertPath selectOverMemExpertPath(bool overmemOn, bool syncEnvOn, bool slotAvailable,
                                          bool storageReady) {
    if (!overmemOn) return OverMemExpertPath::FullMemory;
    // 同步按需读是槽位/预取不可用时的回退终点；显式同步开关（QWEN4EXP_VD01_SYNCREAD）
    // 直接选同步路径。
    if (storageReady && (syncEnvOn || !slotAvailable)) return OverMemExpertPath::SyncRead;
    if (slotAvailable) return OverMemExpertPath::SlotDispatch;
    if (storageReady) return OverMemExpertPath::SyncRead;
    return OverMemExpertPath::FullMemory;
}

}  // namespace engine
