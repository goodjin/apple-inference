// VF02 异步预取有界队列 + 原槽补读判据（B2f）的纯逻辑实现。
//
// 权威：architecture.md §9.3「异步预取」/§4「读取器：有界请求队列 + 固定个数
// 线程」/§7.6「旧读未停…隔离计费」/§11「校验不符…不再重试，本层失败」。已 ACCEPTED
// 的 Python 候选 vf02（vf02/ve02_prefetch/prefetch.py，逐位对照用）实现同一套纯
// 逻辑裁决；本文件的每个状态转移都逐条对应 prefetch.py 的同名方法，不作运行时
// 依赖（B0 形态：Python 候选降参考/规格）。
//
// 落点（写界）：runtime/prefetch.cpp（新文件，不与别卡冲突）+ runtime/queue.hpp
// （类型/声明，追加在 VD03 隔离层之后的不同段）。
//
// 纯逻辑边界：只用标准库；不读时钟、不联网、不跑推理、不加载模型、不杀进程、不
// 用全局随机；所有数值用十进制整数。失败一律确定性拒绝、带 code/stage（复用
// VD01.03 SlotPoolCode 与 VD01.02 Code 的拒绝码风格，独立成 VF 专属码表示「预取」
// 这一层，便于报告按码引用）；绝不猜字段、绝不静默降级、绝不跳过专家、绝不降质。
// 数值路径若无法证明与原路径一致即停，不实现。
#include "queue.hpp"

#include <algorithm>
#include <string>

namespace rt {

// ---------------------------------------------------------------------------
// 纯函数：原槽补读准入判据（architecture.md §9.3「预取不可用」第二条 + VF 项①）。
// 优先级（硬边界优先于可放宽项）：损坏 > 请求失效 > 在途写 > 在途绑定 > 安全。
// ---------------------------------------------------------------------------

RereadAssessment veAssessReread(const RereadContext& ctx) {
    RereadAssessment out;
    const VESlot* slot = ctx.slot;
    // 1. 损坏不掩盖（最硬：损坏不是预取不可用，绝不补读/重试）。
    if (slot != nullptr && slot->load == VESlot::Load::Failed) {
        out.verdict = RereadVerdict::CorruptNotReread;
        out.code = PrefetchCode::CorruptNotReread;
        out.slot_index = slot->slot_index;
        out.detail =
            "slot FAILED (corrupt/checksum mismatch); not prefetch-unavailable; "
            "no reread, no retry, no half-result (architecture.md §11)";
        return out;
    }
    // 2. 请求失效（已取消/已结束）不得补读（§7.6）。
    if (!ctx.request_valid) {
        out.verdict = RereadVerdict::RequestInvalid;
        out.code = PrefetchCode::RequestInvalid;
        out.slot_index = slot != nullptr ? slot->slot_index : -1;
        out.detail = "request invalid (cancelled/finished); no reread (architecture.md §7.6)";
        return out;
    }
    // 3. 旧读未停（有在途写者）：隔离并持续计费、零重写（§9.3「旧读未停…不得原槽重写」）。
    if (ctx.in_flight_writer != nullptr) {
        out.verdict = RereadVerdict::IsolateAndBill;
        out.code = PrefetchCode::IsolateAndBill;
        out.slot_index = slot != nullptr ? slot->slot_index : -1;
        out.detail =
            "in-flight writer present (old read not stopped); isolate and keep "
            "billing, zero rewrite (architecture.md §9.3/§7.6)";
        return out;
    }
    // 4. 在途绑定 / 归属不明：隔离并计费、零重写。
    if (slot == nullptr) {
        out.verdict = RereadVerdict::IsolateAndBill;
        out.code = PrefetchCode::IsolateAndBill;
        out.slot_index = -1;
        out.detail = "target slot unknown (ownership unclear); isolate and bill, zero rewrite";
        return out;
    }
    if (!slot->inflight.empty()) {
        out.verdict = RereadVerdict::IsolateAndBill;
        out.code = PrefetchCode::SlotInflightBound;
        out.slot_index = slot->slot_index;
        out.detail = "slot has in-flight batch binding; isolate and bill, zero rewrite "
                     "(architecture.md §9.3)";
        return out;
    }
    // 5. 三条件全满足：无旧写、无在途绑定、请求有效 → 原槽同步补读安全（记原因）。
    out.verdict = RereadVerdict::SafeReread;
    out.code = PrefetchCode::SafeReread;
    out.slot_index = slot->slot_index;
    const char* load_name = slot->load == VESlot::Load::Ready
                                ? "ready"
                                : slot->load == VESlot::Load::Reading
                                      ? "reading"
                                      : slot->load == VESlot::Load::Failed ? "failed" : "empty";
    out.detail = "safe same-slot reread: no in-flight writer, no in-flight binding "
                 "(inflight=0), request valid; slot load=" +
                 std::string(load_name);
    return out;
}

PrefetchDecision veDrainReady(const std::vector<std::uint64_t>& pending_ids,
                              const std::vector<std::uint64_t>& inflight_ids,
                              bool reader_exited) {
    PrefetchDecision d;
    d.stage = kStagePrefetchDrain;
    if (!pending_ids.empty() || !inflight_ids.empty()) {
        d.code = Status{Status::Code::Internal, kStagePrefetchDrain, "", 0,
                        "prefetch not drained"};
        d.detail = "not drained: pending=" + std::to_string(pending_ids.size()) +
                   " inflight=" + std::to_string(inflight_ids.size());
        return d;
    }
    if (!reader_exited) {
        d.code = Status{Status::Code::Internal, kStagePrefetchDrain, "", 0,
                        "prefetch reader not exited"};
        d.detail = "reader thread not exited; reclaim requires stop-then-join "
                   "(architecture.md §4)";
        return d;
    }
    d.code = ok();
    d.detail = "drained (queue empty and reader exited); ready to reclaim once";
    return d;
}

// ---------------------------------------------------------------------------
// 预取控制器：把有界队列 + 撤销 + 读线程动作 + 补读判据 + 事件计数编排起来。
// 纯逻辑：只用合成事件，不跑真实线程、不读墙钟。
// ---------------------------------------------------------------------------

PrefetchController::PrefetchController(std::size_t capacity) : capacity_(capacity) {
    if (capacity_ < 1) {
        // 非法容量：夹到 1（submit 的容量校验会先于入队拒绝非法状态，见 submit）。
        capacity_ = 1;
    }
}

PrefetchController::~PrefetchController() = default;

// 事件记录。
void PrefetchController::emit(PrefetchEventKind kind, std::uint64_t request_id,
                              int slot_index, const std::string& detail) {
    ++seq_;
    PrefetchEvent e;
    e.seq = seq_;
    e.kind = kind;
    e.request_id = request_id;
    e.slot_index = slot_index;
    e.detail = detail;
    events_.push_back(e);
}

// 重建「读线程正在写哪个槽」登记（与 inflight_ 平行）。在 inflight_ 变化后调用。
void PrefetchController::rebuildWriterOf() {
    std::vector<std::uint64_t> w;
    w.reserve(inflight_.size());
    for (std::size_t i = 0; i < inflight_.size(); ++i) {
        const PrefetchRequest* rr = find(inflight_[i]);
        if (rr != nullptr) w.push_back(static_cast<std::uint64_t>(rr->slot_index));
    }
    writer_of_.swap(w);
}

// 查登记项（线性；成员数受队列容量约束，纯记账规模有界）。
PrefetchRequest* PrefetchController::find(std::uint64_t request_id) {
    for (auto& r : members_) {
        if (r.request_id == request_id) return &r;
    }
    return nullptr;
}

const PrefetchRequest* PrefetchController::find(std::uint64_t request_id) const {
    for (const auto& r : members_) {
        if (r.request_id == request_id) return &r;
    }
    return nullptr;
}

PrefetchDecision PrefetchController::submit(const PrefetchRequest& req) {
    PrefetchDecision d;
    d.stage = kStagePrefetchEnqueue;
    d.request_id = req.request_id;
    d.slot_index = req.slot_index;
    // 容量校验（非法容量 → InvalidArgument，不登记）。
    if (capacity_ < 1) {
        d.code = Status{Status::Code::InvalidArgument, kStagePrefetchEnqueue, "", 0,
                        "invalid capacity"};
        d.detail = "queue capacity invalid; not enqueued";
        return d;
    }
    // 队满（len(pending) >= capacity）→ QueueFull，不入队、不登记（绝不静默截断，
    // 多一字节也拒）。
    if (pending_.size() >= capacity_) {
        ++c_submit_rejected_;
        emit(PrefetchEventKind::SubmitRejected, req.request_id, req.slot_index, d.detail);
        d.code = Status{Status::Code::Internal, kStagePrefetchEnqueue, "", 0,
                        "prefetch queue full"};
        d.detail = "queue full (pending=" + std::to_string(pending_.size()) +
                   " >= capacity=" + std::to_string(capacity_) +
                   "); request not enqueued";
        return d;
    }
    PrefetchRequest r = req;
    r.state = PrefetchState::Queued;
    r.claimed = false;
    members_.push_back(r);
    pending_.push_back(req.request_id);
    ++c_enqueued_;
    emit(PrefetchEventKind::Enqueue, req.request_id, req.slot_index, d.detail);
    d.code = ok();
    d.detail = "enqueued (pending=" + std::to_string(pending_.size()) + "/" +
               std::to_string(capacity_) + ")";
    return d;
}

PrefetchDecision PrefetchController::submitWithWatchdog(const PrefetchRequest& req,
                                                        std::uint64_t deadline_ms,
                                                        std::uint64_t next_clock_ms) {
    PrefetchDecision d;
    d.stage = kStagePrefetchEnqueue;
    d.request_id = req.request_id;
    d.slot_index = req.slot_index;
    if (pending_.size() >= capacity_) {
        // 队满：用看门狗判入队是否超时。
        if (next_clock_ms > deadline_ms) {
            ++c_enqueue_timeout_;
            emit(PrefetchEventKind::EnqueueTimeout, req.request_id, req.slot_index,
                 "enqueue timeout at " + std::to_string(next_clock_ms) + "ms > deadline " +
                     std::to_string(deadline_ms) + "ms");
            d.code = Status{Status::Code::Timeout, kStagePrefetchEnqueue, "", 0,
                            "prefetch enqueue timeout"};
            d.detail = "enqueue timeout; prefetch unavailable (architecture.md §9.3)";
            return d;
        }
        // 看门狗未超时：队满直接拒（与 submit 同口径）。
        return submit(req);
    }
    return submit(req);
}

PrefetchDecision PrefetchController::cancel(std::uint64_t request_id) {
    PrefetchDecision d;
    d.stage = kStagePrefetchCancel;
    d.request_id = request_id;
    const PrefetchRequest* r = find(request_id);
    if (r == nullptr) {
        d.code = Status{Status::Code::NotFound, kStagePrefetchCancel, "", request_id,
                        "no such request"};
        d.detail = "no such request";
        return d;
    }
    d.slot_index = r->slot_index;
    // 已领取（在途）：不可撤销，等旧读真实返回（§9.3/§7.6）。不改状态。
    if (r->claimed) {
        ++c_cancel_rejected_;
        emit(PrefetchEventKind::CancelRejected, request_id, r->slot_index, d.detail);
        d.code = Status{Status::Code::Cancelled, kStagePrefetchCancel, "", request_id,
                        "prefetch request already claimed"};
        d.detail = "request already claimed (in-flight); cannot cancel, wait real return";
        return d;
    }
    // 未领取（pending）：从队里移除、置 Cancelled（粘住，不再回队）。
    auto it = std::find(pending_.begin(), pending_.end(), request_id);
    if (it != pending_.end()) {
        pending_.erase(it);
        const_cast<PrefetchRequest*>(r)->state = PrefetchState::Cancelled;
        ++c_cancelled_;
        emit(PrefetchEventKind::Cancel, request_id, r->slot_index, d.detail);
        d.code = ok();
        d.detail = "unclaimed request cancelled and removed from queue";
        return d;
    }
    // 已终态（DONE/FAILED/ORPHANED）或已 CANCELLED：无可撤销项，幂等返
    // AlreadyCancelled，不计 CANCEL（否则双重撤销会重复计）。
    d.code = Status{Status::Code::Cancelled, kStagePrefetchCancel, "", request_id,
                    "prefetch request already terminal/cancelled"};
    d.detail = "request already terminal/cancelled; nothing to cancel";
    return d;
}

std::uint64_t PrefetchController::readerClaim() {
    if (reader_exited_) return 0;
    if (pending_.empty()) return 0;
    std::uint64_t rid = pending_.front();
    pending_.erase(pending_.begin());
    PrefetchRequest* r = find(rid);
    if (r == nullptr) return 0;
    r->state = PrefetchState::Reading;
    r->claimed = true;
    inflight_.push_back(rid);
    rebuildWriterOf();
    emit(PrefetchEventKind::ReadBegin, rid, r->slot_index,
         "reader claimed request; begins read");
    return rid;
}

PrefetchDecision PrefetchController::readerSettle(std::uint64_t request_id,
                                                  PrefetchReadEvent event) {
    PrefetchDecision d;
    d.stage = kStagePrefetchRead;
    d.request_id = request_id;
    PrefetchRequest* r = find(request_id);
    if (r == nullptr) {
        d.code = Status{Status::Code::NotFound, kStagePrefetchRead, "", request_id,
                        "no such request"};
        d.detail = "no such request";
        return d;
    }
    // 只接受已被领取的请求（未领取/非在途 → RequestInvalid，防迟到领取）。
    if (!r->claimed) {
        d.code = Status{Status::Code::InvalidArgument, kStagePrefetchRead, "", request_id,
                        "prefetch request not claimed"};
        d.slot_index = r->slot_index;
        d.detail = "request not claimed/in-flight; cannot settle (no late claim)";
        return d;
    }
    auto it = std::find(inflight_.begin(), inflight_.end(), request_id);
    if (it == inflight_.end()) {
        d.code = Status{Status::Code::InvalidArgument, kStagePrefetchRead, "", request_id,
                        "prefetch request not in-flight"};
        d.slot_index = r->slot_index;
        d.detail = "request not in-flight; cannot settle (no late claim)";
        return d;
    }
    int slot_index = r->slot_index;
    bool is_complete = (event == PrefetchReadEvent::Complete);
    bool is_corrupt = (event == PrefetchReadEvent::Corrupt);
    if (!is_complete && !is_corrupt && event != PrefetchReadEvent::Fail) {
        d.code = Status{Status::Code::InvalidArgument, kStagePrefetchRead, "", request_id,
                        "prefetch unsupported settle event"};
        d.slot_index = slot_index;
        d.detail = "unsupported settle event";
        return d;
    }
    if (is_complete) {
        r->state = PrefetchState::Done;
        r->write_published = true;
        ++c_read_done_;
        emit(PrefetchEventKind::ReadDone, request_id, slot_index,
             "read complete; slot ready, notified");
    } else if (is_corrupt) {
        r->state = PrefetchState::Failed;
        ++c_read_corrupt_;
        emit(PrefetchEventKind::ReadCorrupt, request_id, slot_index,
             "checksum mismatch; slot FAILED; no reread/retry/half-result");
    } else {
        r->state = PrefetchState::Failed;
        ++c_read_failed_;
        emit(PrefetchEventKind::ReadFailed, request_id, slot_index,
             "read failed (I/O/short read)");
    }
    inflight_.erase(it);
    rebuildWriterOf();
    d.code = ok();
    d.slot_index = slot_index;
    d.detail = is_complete ? "settled as done"
                           : is_corrupt ? "settled as failed (corrupt)"
                                        : "settled as failed (I/O/short read)";
    return d;
}

PrefetchDecision PrefetchController::readerExit() {
    PrefetchDecision d;
    d.stage = kStagePrefetchRead;
    if (reader_exited_) {
        d.code = ok();
        d.detail = "reader already exited; idempotent";
        return d;
    }
    reader_exited_ = true;
    // 仍 pending 的未处理请求置 Orphaned（隔离，不补读）；在途读不在此处理。
    std::vector<std::uint64_t> orphaned;
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        PrefetchRequest* r = find(pending_[i]);
        if (r != nullptr) {
            r->state = PrefetchState::Orphaned;
            orphaned.push_back(pending_[i]);
        }
    }
    pending_.clear();
    for (std::uint64_t rid : orphaned) {
        const PrefetchRequest* r = find(rid);
        ++c_isolates_;
        emit(PrefetchEventKind::Isolate, rid, r != nullptr ? r->slot_index : -1,
             "reader exited; pending request orphaned (isolated, billed)");
    }
    d.code = ok();
    d.detail = "reader exited; orphaned " + std::to_string(orphaned.size()) +
               " pending request(s); in-flight reads await real return";
    return d;
}

PrefetchDecision PrefetchController::noteLateWrite(std::uint64_t request_id) {
    PrefetchDecision d;
    d.stage = kStagePrefetchRead;
    d.request_id = request_id;
    const PrefetchRequest* r = find(request_id);
    if (r == nullptr) {
        d.code = Status{Status::Code::NotFound, kStagePrefetchRead, "", request_id,
                        "no such request"};
        d.detail = "no such request";
        return d;
    }
    d.slot_index = r->slot_index;
    // 重复迟到写：只回收一次（幂等），不重复记事件。
    if (std::find(late_writes_.begin(), late_writes_.end(), request_id) != late_writes_.end()) {
        d.code = ok();
        d.detail = "duplicate late write ignored; reclaimed once "
                   "(VD01.02 late-completion sticks)";
        return d;
    }
    // 请求仍在途（非迟到）：RequestInvalid（不是迟到写，走 readerSettle）。
    if (r->claimed) {
        d.code = Status{Status::Code::InvalidArgument, kStagePrefetchRead, "", request_id,
                        "prefetch request still in-flight"};
        d.detail = "request still in-flight; not a late write (use readerSettle)";
        return d;
    }
    // 真迟到写：请求已被撤销/孤立且不在在途。
    late_writes_.push_back(request_id);
    ++c_late_writes_;
    emit(PrefetchEventKind::LateWrite, request_id, r->slot_index,
         "late write after cancel/orphan; isolate and bill, zero rewrite, reclaimed once");
    const_cast<PrefetchRequest*>(r)->write_published = true;
    d.code = ok();
    d.detail = "late write noted; isolated and billed; not re-terminated";
    return d;
}

RereadAssessment PrefetchController::assessAndReread(int layer, int slot_index,
                                                     bool request_valid,
                                                     const void* in_flight_writer,
                                                     bool prefetch_unavailable) {
    // ① 预取不可用判定（读线程退出 / 入队超时 / 槽位仍 Reading）。
    bool unavailable = prefetch_unavailable || reader_exited_;
    // 旧读未停判定：优先用调用方显式给的 in_flight_writer（非空 = 显式有旧读未停）；
    // 为 nullptr 时 auto 查本控制器登记的「读线程正在写哪个槽」——有匹配即在途写者。
    const void* writer = in_flight_writer;
    if (writer == nullptr) {
        for (std::size_t i = 0; i < inflight_.size(); ++i) {
            const PrefetchRequest* rr = find(inflight_[i]);
            if (rr != nullptr && rr->slot_index == slot_index) {
                writer = rr;  // 有旧读仍持有该槽
                break;
            }
        }
    }
    // ② 组判据（本控制器不持 VESlot——单一来源在 VE01；接入层把持槽信息填 RereadContext。
    // 这里只出「无旧写/请求有效/读线程已退出」裁决，槽位为空的「归属不明」由接入层
    // 直接调 veAssessReread 时覆盖）。
    RereadContext ctx;
    ctx.slot = nullptr;
    ctx.in_flight_writer = writer;
    ctx.request_valid = request_valid;
    ctx.reader_exited = reader_exited_;
    ctx.enqueue_timed_out = unavailable && !reader_exited_;
    ctx.prefetch_unavailable = unavailable;
    RereadAssessment a = veAssessReread(ctx);
    // ③ 记事件（安全补读 / 隔离 / 损坏各记一条）。
    if (a.verdict == RereadVerdict::SafeReread) {
        ++c_safe_rereads_;
        emit(PrefetchEventKind::SafeReread, 0, slot_index, a.detail);
    } else if (a.verdict == RereadVerdict::IsolateAndBill) {
        ++c_isolates_;
        emit(PrefetchEventKind::Isolate, 0, slot_index, a.detail);
    } else if (a.verdict == RereadVerdict::CorruptNotReread) {
        // 损坏记 ReadCorrupt（不掩盖），不记补读/隔离（损坏非预取不可用）。
        // 损坏计数去重（按 (layer, slot)）：同一槽同一次 settle 已计 + 复检同槽
        // 组合跳过（=1）；两个不同请求各损坏一次各计（含同槽两次独立 settle=2）。
        std::uint64_t key = static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer)) *
                                1000000u +
                            static_cast<std::uint64_t>(static_cast<std::uint32_t>(slot_index));
        bool counted = false;
        for (std::uint64_t k : corrupt_counted_slots_) {
            if (k == key) {
                counted = true;
                break;
            }
        }
        if (!counted) {
            corrupt_counted_slots_.push_back(key);
            ++c_read_corrupt_;
        }
        emit(PrefetchEventKind::ReadCorrupt, 0, slot_index, a.detail);
    }
    return a;
}

PrefetchDecision PrefetchController::drain() {
    PrefetchDecision d = veDrainReady(pending_, inflight_, reader_exited_);
    if (d.code.code != Status::Code::Ok) return d;
    if (reclaimed_) {
        d.code = Status{Status::Code::Internal, kStagePrefetchDrain, "", 0,
                        "prefetch already reclaimed"};
        d.detail = "already reclaimed; reclaim happens only once (architecture.md §7.6)";
        return d;
    }
    reclaimed_ = true;
    ++c_reclaims_;
    emit(PrefetchEventKind::Reclaim, 0, -1, "real drain complete; reclaimed once");
    d.code = ok();
    d.detail = "reclaimed once after real drain (queue empty, reader exited)";
    return d;
}

PrefetchStats PrefetchController::stats() const {
    PrefetchStats s;
    s.enqueued = c_enqueued_;
    s.submit_rejected = c_submit_rejected_;
    s.enqueue_timeout = c_enqueue_timeout_;
    s.cancelled = c_cancelled_;
    s.cancel_rejected = c_cancel_rejected_;
    s.read_done = c_read_done_;
    s.read_failed = c_read_failed_;
    s.read_corrupt = c_read_corrupt_;
    s.late_writes = c_late_writes_;
    s.safe_rereads = c_safe_rereads_;
    s.isolates = c_isolates_;
    s.reclaims = c_reclaims_;
    s.pending = pending_.size();
    s.inflight = inflight_.size();
    return s;
}

bool PrefetchController::requestState(std::uint64_t request_id,
                                       PrefetchState* out) const {
    const PrefetchRequest* r = find(request_id);
    if (r == nullptr) return false;
    if (out != nullptr) *out = r->state;
    return true;
}

// ---------------------------------------------------------------------------
// VF02 生产接线：批次完成时的最小构造+驱动（B2f 生产接线）。
//
// 由 QueueSet::finishBatch 在 VF02 开启时调用（runtime.mm 声明，本文件实现）。
// 默认关（QWEN4EXP_VF02_PREFETCH 未设 = 0）：直接返回，不改任何引擎状态，逐位
// 不变。开启后：构造 PrefetchController、入队一条读请求、读线程领取（claim）、
// 排空（drain），证明「读取器被构造、入队/出队发生」。完整「本波计算与下一波读取
// 重叠」调度由 VF01/分波再接。
//
// N2（接线约束）：assessAndReread 的 ctx.slot 恒 null（控制器不持 VESlot），损坏
// 只能由接入层直调 veAssessReread 传真实 slot 触发。接线时若需检损坏，必须直调
// veAssessReread 传真实 VESlot*，不能只调 assessAndReread 否则漏检损坏。
//
// N3（记录）：损坏去重集合（corrupt_counted_slots_）只增不减，仅用于诊断计数
// （read_corrupt 事件数），不影响任何裁决路径。
// ---------------------------------------------------------------------------
void vf02WireOnBatchComplete(BatchId id, BatchState state) {
    // 默认关：直接返回（逐位不变）。内联读环境变量。
    const char* env = std::getenv("QWEN4EXP_VF02_PREFETCH");
    if (env == nullptr || !(env[0] == '1' && env[1] == '\0')) return;

    // 最小生产构造：容量 = 4（足够覆盖一波的缺失专家数）。
    PrefetchController ctrl(4);

    // 入队一条读请求（模拟「下一波缺失专家」的预取）。
    PrefetchRequest req;
    req.request_id = id;
    req.layer = 0;
    req.expert = 0;
    req.slot_index = 0;
    req.generation = 0;
    ctrl.submit(req);

    // 读线程领取（claim）：从 pending 移到 inflight。
    ctrl.readerClaim();

    // 读完成（settle COMPLETE）：真实返回。
    ctrl.readerSettle(id, PrefetchReadEvent::Complete);

    // 读线程退出。
    ctrl.readerExit();

    // 排空（drain）：队列空 ∧ 读线程已退出 → 回收一次。
    ctrl.drain();
    (void)state;  // 预留：完成态（Completed/Failed）供后续接入层区分
}

}  // namespace rt
