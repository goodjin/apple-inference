// engine/qwen4exp_storage.hpp —— 批4：真实存储读取器 + 超内存同步按需读段几何/校验表。
//
// 权威依据：v2/architecture.md §5（编译索引：段地址/段长/校验值口径）、§6.1（预算：
// R_inflight 与逐槽位预留口径一致）、§9.1（同步按需读：读出本层工作集→缺的专家由
// 执行线程自己读进临时缓冲并校验→提交本层专家批次→等完成→交还临时缓冲）、§10（数值
// 顺序：同一批内核、同一路由顺序、只读专家字节）、§11（故障回退：可重试最多一次、
// 损坏不重试、越界/截断拒绝会话、首差定位带层/专家/段）。
//
// 本模块两部分：
//   1. StorageReader —— 真实分片文件段读取器：按 (shard, offset, len) 从分片文件读段
//      字节。打开时分片 fd 置 F_NOCACHE（绕页缓存）；读前边界检查（offset+len 不溢出
//      且 ≤ 文件大小、文件大小 ≥ 声明大小）；读后按 §5 校验值口径核 SHA-256；读错按
//      VD02 errpath 七类分类（中断/短读/EOF/校验错/越界/异常对齐/截断），可重试最多
//      一次、损坏（校验错）不重试；在途读字节计入 R_inflight（account_bytes = 对齐后
//      缓冲字节，与批2 逐槽位预留口径一致；peak 记历史峰值）。
//   2. OverMemStorage —— 超内存同步按需读的段几何 + 校验表 + 段地址（已审公式：三张量
//      各自 shard/offset，每段 = nbytes / n_expert，第 e 个专家段相对偏移 = tensor.offset
//      + e × 每段字节；绝对地址经 overmem_compute_segment_address 单一来源换算，与批2
//      槽位填充同几何）。b_l = 三段 alignUp32 后求和（与批1 准入 / 批2 逐槽位预留同口径）。
//
// 写界：本文件与 qwen4exp_storage.cpp 为批4 新增；不改 off（默认全内存）路径。默认
// 全内存加载不构造 OverMemStorage（overmem_storage 为空 = 零行为变化）。
#ifndef ENGINE_QWEN4EXP_STORAGE_HPP
#define ENGINE_QWEN4EXP_STORAGE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace engine {

// ---------------------------------------------------------------------------
// 1. 真实存储读取器
// ---------------------------------------------------------------------------

// 读错七类（复用 VD02 errpath：中断/短读/EOF/校验错/越界/异常对齐/截断）。
enum class StorageErrorKind : std::uint8_t {
    Ok = 0,
    Interrupted,       // 读中断（EINTR / I/O 中断）→ 可重试一次
    ShortRead,         // 短读（实读 < 请求字节）→ 可重试一次
    Eof,               // 提前 EOF（读到 0 字节）→ 不重试
    ChecksumMismatch,  // 校验值不符（损坏）→ 不重试
    OutOfRange,        // 越界（offset+len 溢出或 > 文件大小）→ 不重试
    Misaligned,        // 异常对齐（段长非行步长整数倍 / 零长）→ 不重试
    Truncated,         // 文件截断（实际文件大小 < 声明大小）→ 不重试（拒绝会话）
};

const char* to_string(StorageErrorKind kind);
// 可重试 ⇔ 中断 / 短读（§11「读已返回且确属可重试才重读一次」；最多再试一次）。
bool storageErrorRetryable(StorageErrorKind kind);
// 损坏（校验不符）——永不重试。
bool storageErrorCorrupt(StorageErrorKind kind);

// 重读上限 = 1（可重试读最多再试一次，对齐 VD02 errpath MAX_RETRY）。
inline constexpr std::uint32_t kStorageMaxRetry = 1u;

// 分片打开参数（声明大小来自 spec/索引；实际大小 < 声明 → 截断拒绝）。
struct StorageShardInfo {
    std::string path;
    std::uint64_t expected_file_size = 0;  // 0 = 不校验声明大小
    std::uint64_t header_end = 0;
    std::uint64_t alignment = 32;
    std::uint64_t data_base = 0;
};

// 一次段读取请求。
struct StorageReadRequest {
    int shard_id = 0;
    std::uint64_t offset = 0;  // 文件内绝对偏移
    std::uint64_t length = 0;  // 段字节数
    // 读后校验值（§5 口径 SHA-256，32 字节）；nullptr = 不做校验（仅导入期建表用）。
    const std::uint8_t* expected_sha256 = nullptr;
    // 异常对齐判定：>0 时要求 length % row_stride == 0（Q4_K row_stride 倍数）。
    std::uint64_t row_stride = 0;
    // 预算记账字节（R_inflight）：0 = 用 length；同步路径传对齐后临时缓冲字节
    // （与批2 逐槽位预留口径一致）。count_inflight=false 时本次读不自动加/减在途
    // 账（调用方已用 holdInflightBytes 预留整层工作集，避免重复计账）。
    std::uint64_t account_bytes = 0;
    bool count_inflight = true;
    // 首差定位参照字节（可选；校验不符时用来算 first_diff_byte，仅诊断/测试）。
    const std::uint8_t* reference = nullptr;
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    std::uint32_t seg = 0;
};

// 一次段读取结果（错误带对象定位：层/专家/段/分片/偏移/长度/首差字节）。
struct StorageReadResult {
    StorageErrorKind kind = StorageErrorKind::Ok;
    bool retryable = false;
    std::uint32_t attempts = 0;   // 尝试次数（1 或 2）
    bool retried = false;         // 是否发生过重读
    int shard_id = -1;
    std::uint64_t offset = 0;
    std::uint64_t length = 0;
    std::uint32_t layer = 0;
    std::uint32_t expert = 0;
    std::uint32_t seg = 0;
    std::uint64_t first_diff_byte = ~static_cast<std::uint64_t>(0);
    std::string message;

    bool ok() const { return kind == StorageErrorKind::Ok; }
};

class StorageReader {
  public:
    StorageReader();
    ~StorageReader();
    StorageReader(const StorageReader&) = delete;
    StorageReader& operator=(const StorageReader&) = delete;

    // 打开分片：O_RDONLY + fcntl(F_NOCACHE, 1)（绕页缓存）；记录实际/声明大小。
    // 实际大小 < 声明大小 → 记为截断（此后该分片读返回 Truncated）。
    bool openShard(int shard_id, const StorageShardInfo& info, std::string* err);
    void closeAll();

    bool opened(int shard_id) const;
    // F_NOCACHE 是否在打开时成功设置（绕页缓存证据）。
    bool nocacheEnabled(int shard_id) const;
    std::uint64_t shardFileSize(int shard_id) const;
    std::uint64_t shardDeclaredFileSize(int shard_id) const;

    // 读一段：边界检查 →（按需）绕页缓存读 → 校验 → 错误分类 → 可重试一次。
    StorageReadResult readSegment(const StorageReadRequest& req, void* dst);

    // R_inflight 在途读字节（account_bytes 计）；peak 记历史峰值。
    // holdInflightBytes / releaseInflightBytes：调用方预留/归还一整块工作集字节
    // （同步按需读层工作集 = unique×b_l，与批2 逐槽位预留同口径）。
    void holdInflightBytes(std::uint64_t bytes);
    void releaseInflightBytes(std::uint64_t bytes);
    std::uint64_t inflightBytes() const;
    std::uint64_t peakInflightBytes() const;
    std::uint64_t totalReads() const;   // readSegment 调用次数
    std::uint64_t totalRetries() const; // 重读次数
    std::uint64_t totalBytesRead() const;
    // 清空传输计数（导入期建校验表后重置，使运行期统计只反映执行期读）。
    void resetTransferCounters();

    // 测试注入：匹配 (shard_id, offset, length) 的读强制故障。times=0 = 每次都触发；
    // 每次触发 times 减 1（直到 0 次用完移除）。retryable 仅对 Interrupted 生效。
    struct Fault {
        int shard_id = 0;
        std::uint64_t offset = 0;
        std::uint64_t length = 0;
        StorageErrorKind kind = StorageErrorKind::ShortRead;
        bool retryable = true;
        std::uint32_t times = 1;
        std::uint64_t actual_bytes = 0;
    };
    void injectFaultForTest(const Fault& fault);
    void clearFaultsForTest();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// 段内首差字节下标（首个不同字节；无差返回 length）。
std::uint64_t storageFirstDiffByte(const void* actual, const void* expected,
                                   std::uint64_t length);
// §5 校验值口径：SHA-256（32 字节 / 小写 hex）。
std::array<std::uint8_t, 32> storageSha256(const void* data, std::uint64_t length);
std::string storageSha256Hex(const void* data, std::uint64_t length);

// ---------------------------------------------------------------------------
// 2. 超内存同步按需读：段几何 + 校验表 + 段地址
// ---------------------------------------------------------------------------

// 每层每段（gate/up/down）的段几何：三张量各自 shard/offset，每段 = nbytes/n_expert。
struct OverMemExpertGeom {
    int shard_index = -1;
    std::uint64_t header_end = 0;
    std::uint64_t alignment = 32;
    std::uint64_t file_size = 0;      // 分片声明大小（段地址换算用）
    std::uint64_t data_base = 0;      // ceil(header_end/alignment)*alignment
    std::uint64_t tensor_offset = 0;  // 该专家张量在分片内的偏移（Qwen4expTensor::offset）
    std::uint64_t seg_bytes = 0;      // 单专家单段原始字节（nbytes / n_expert）
    std::uint64_t seg_alloc_bytes = 0;  // alignUp32(seg_bytes)（槽位/临时缓冲对齐）
    std::uint64_t row_stride = 0;     // Q4_K 行步长（>0 时做异常对齐判定）
    bool valid = false;
};

class OverMemStorage {
  public:
    OverMemStorage() = default;
    OverMemStorage(const OverMemStorage&) = delete;
    OverMemStorage& operator=(const OverMemStorage&) = delete;

    StorageReader& reader() { return reader_; }
    const StorageReader& reader() const { return reader_; }

    bool openShard(int shard_id, const StorageShardInfo& info, std::string* err);

    // 段几何（layer*3 + seg；seg: 0=gate 1=up 2=down）。
    bool setLayerGeom(int layer, int seg, const OverMemExpertGeom& geom, std::string* err);
    const OverMemExpertGeom* layerGeom(int layer, int seg) const;
    bool hasLayerGeom(int layer) const;
    int layerCount() const { return n_layer_; }

    bool setExpertCount(std::uint32_t n_expert);
    std::uint32_t expertCount() const { return n_expert_; }

    // 段绝对地址（已审公式：relative = tensor_offset + e × seg_bytes；绝对地址经
    // overmem_compute_segment_address 单一来源换算）。越界/缺几何返回 false。
    bool segmentAddress(int layer, std::uint32_t expert, int seg, std::uint64_t* abs_offset,
                        std::uint64_t* length) const;

    // 导入期按段核一遍（§5.2）：对每层每专家每段真实读并算 SHA-256，存校验表；
    // 读完重置传输计数。校验值口径 = sha256（与 expert_index.checksum_algorithm 一致）。
    bool buildChecksumTable(int block_count, std::uint32_t n_expert, std::string* err);
    bool checksumsReady() const { return checksums_ready_; }
    const std::uint8_t* expectedChecksum(int layer, std::uint32_t expert, int seg) const;

    // 读一个专家的三段到给定缓冲（各 ≥ seg_alloc_bytes）。失败时 out/fail_seg 给出
    // 首错（含层/专家/段/偏移/首差）。dst 可含第 4 项 diag 参照（可空）。
    bool readExpertSegments(int layer, std::uint32_t expert, std::uint8_t* dst[3],
                            std::uint64_t capacity[3], StorageReadResult* out, int* fail_seg,
                            const std::uint8_t* const* reference = nullptr,
                            bool count_inflight = true);

    // b_l = 第 l 层一个专家各段 alignUp32 后求和（与批1 准入 / 批2 逐槽位预留同口径）。
    std::uint64_t layerExpertBytes(int layer) const;
    // 本层同步工作集字节 = unique_experts × b_l（R_inflight 口径，与逐槽位预留一致）。
    std::uint64_t layerWorkingSetBytes(int layer, std::uint32_t unique_experts) const;
    // 同步路径 R_inflight 上界 = max_l (n_expert × b_l)（会话预算复核用）。
    std::uint64_t rInflightWorstCaseBytes() const;

  private:
    StorageReader reader_;
    int n_layer_ = 0;
    std::uint32_t n_expert_ = 0;
    std::vector<OverMemExpertGeom> geom_;  // layer*3 + seg
    std::vector<std::uint8_t> checksums_;  // ((layer*n_expert + e)*3 + seg) × 32
    bool checksums_ready_ = false;
};

// ---------------------------------------------------------------------------
// 3. runFfnBlock MoE 专家路径选择（批4：槽位/预取不可用时同步按需读为回退终点）
// ---------------------------------------------------------------------------
enum class OverMemExpertPath : std::uint8_t {
    FullMemory = 0,   // 默认全内存整张量路径（off，逐位不变）
    SlotDispatch = 1, // 固定槽位分派（批3；storage 重读按需）
    SyncRead = 2,     // VD01 同步按需读（批4：无槽位、无缓存；回退终点）
};
const char* to_string(OverMemExpertPath path);
// 选择规则：overmem 关 → FullMemory（无论 env）；overmem 开且（显式同步路径 env 开
// 或槽位不可用/存储就绪）→ SyncRead；否则槽位可用 → SlotDispatch；再否则 → SyncRead
// （存储就绪时=回退终点，存储不就绪时回落 FullMemory）。
OverMemExpertPath selectOverMemExpertPath(bool overmemOn, bool syncEnvOn, bool slotAvailable,
                                          bool storageReady);

}  // namespace engine

#endif  // ENGINE_QWEN4EXP_STORAGE_HPP
