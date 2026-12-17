#!/usr/bin/env python3
"""C04 determinism comparison.

For each (tag, case) compares run r1 vs r2:
  - logits: .bin float32 vector (n_vocab) -> bitwise diff, max abs/rel error
  - tensor dumps: tensors.log -> per-tensor numeric block -> bitwise + max abs/rel error

Run directory defaults to <repo>/.runs/C04; override with RUN_DIR env var or
the first CLI argument. Markdown is written to <RUN_DIR>/determinism.md unless
--out PATH is given. The comparison logic is unchanged from the .runs original.
"""
import glob, os, re, struct, sys

RUN = os.environ.get("RUN_DIR", "/Users/good/local-ai/apps/apple-inference/.worktrees/C04/.runs/C04")
OUT = None
_args = sys.argv[1:]
if _args and not _args[0].startswith("--"):
    RUN = _args[0]
    _args = _args[1:]
if "--out" in _args:
    OUT = _args[_args.index("--out") + 1]

def find_one(d, pat):
    g = glob.glob(os.path.join(d, pat))
    return g[0] if g else None

def read_logits_bin(d):
    # the logits file is the .bin WITHOUT a suffix; tokens.bin and *-embeddings.bin are other files
    p = find_one(d, "*.bin")
    if p:
        base = os.path.basename(p)
        if base.endswith("-tokens.bin") or base.endswith("-embeddings.bin"):
            # fall back to the plain logits bin
            alt = os.path.join(d, [f for f in os.listdir(d) if f.endswith(".bin") and not f.endswith("-tokens.bin") and not f.endswith("-embeddings.bin")][0])
            p = alt
    if not p or not os.path.exists(p): return None, None
    b = open(p, "rb").read()
    n = len(b)//4
    vals = struct.unpack("<%df" % n, b)
    return vals, p

def parse_tensor_dump(path):
    """Parse llama-debug --tensor-filter --verbose output.

    Returns dict: tensor_name -> list_of_float_values (the [ ... ] numeric block,
    flattened, ignoring the shape header). Lines like:
      common_debug_cb_eval:   attn_norm-0 = (f32) MUL(...) = {896, 5, 1, 1}
          [
              [ [  -0.0280,  0.0220, ... ], ... ],
          ]
          sum = -1.627117
    We capture the numeric entries between '=' and 'sum ='.
    """
    if not path or not os.path.exists(path): return {}
    text = open(path, errors="replace").read()
    out = {}
    # header line pattern
    hdr = re.compile(r"common_debug_cb_eval:\s+([A-Za-z0-9_.\-]+)\s*=.*=.*\{[^}]*\}\s*$")
    lines = text.splitlines()
    i = 0
    cur = None
    while i < len(lines):
        m = hdr.search(lines[i])
        if m:
            cur = m.group(1)
            nums = []
            j = i+1
            # collect until 'sum =' or next 'common_debug_cb_eval:' or blank+header
            while j < len(lines):
                ln = lines[j]
                if ln.strip().startswith("common_debug_cb_eval:"):
                    break
                if "sum =" in ln:
                    break
                # capture numeric tokens
                for tok in re.findall(r"-?\d+\.?\d*(?:[eE][+-]?\d+)?", ln):
                    # skip pure shape ints in braces? we are already past header, body only numbers
                    nums.append(float(tok))
                j += 1
            if cur and nums:
                out[cur] = nums
            i = j
        else:
            i += 1
    return out

def max_abs_rel(a, b):
    if len(a) != len(b):
        return None
    mx_abs = 0.0
    mx_rel = 0.0
    bit_diff = sum(1 for x, y in zip(a, b) if struct.unpack("<I", struct.pack("<f", x))[0]
                   != struct.unpack("<I", struct.pack("<f", y))[0])
    for x, y in zip(a, b):
        d = abs(x - y)
        if d > mx_abs: mx_abs = d
        denom = max(abs(x), abs(y))
        if denom > 0:
            r = d/denom
            if r > mx_rel: mx_rel = r
        else:
            if d > mx_rel: mx_rel = d
    return {"n": len(a), "bit_diff": bit_diff, "max_abs": mx_abs, "max_rel": mx_rel}

def fmt(x):
    if x is None: return "n/a"
    if isinstance(x, float): return "%.3e" % x
    return str(x)

def main():
    rows = []
    for tag in ("main", "small"):
        base = os.path.join(RUN, "oracle-" + tag)
        if not os.path.isdir(base): continue
        for case in sorted(os.listdir(base)):
            d1 = os.path.join(base, case, "r1")
            d2 = os.path.join(base, case, "r2")
            if not (os.path.isdir(d1) and os.path.isdir(d2)): continue
            # logits
            l1, p1 = read_logits_bin(d1)
            l2, p2 = read_logits_bin(d2)
            lres = None
            if l1 and l2:
                lres = max_abs_rel(list(l1), list(l2))
            # tensors
            t1 = parse_tensor_dump(os.path.join(d1, "tensors.log"))
            t2 = parse_tensor_dump(os.path.join(d2, "tensors.log"))
            tnames = sorted(set(t1) & set(t2))
            t_max_abs = 0.0; t_max_rel = 0.0; t_bit = 0; t_n = 0; t_only1 = sorted(set(t1)-set(t2)); t_only2 = sorted(set(t2)-set(t1))
            for tn in tnames:
                r = max_abs_rel(t1[tn], t2[tn])
                if r is None:
                    continue
                t_n += r["n"]
                t_bit += r["bit_diff"]
                if r["max_abs"] > t_max_abs: t_max_abs = r["max_abs"]
                if r["max_rel"] > t_max_rel: t_max_rel = r["max_rel"]
            rows.append({"tag": tag, "case": case, "lres": lres,
                         "tnames": len(tnames), "t_only1": t_only1, "t_only2": t_only2,
                         "t_n": t_n, "t_bit": t_bit, "t_max_abs": t_max_abs, "t_max_rel": t_max_rel})

    # emit markdown
    md = []
    md.append("# C04 确定性比对报告")
    md.append("")
    md.append("比对对象：主模型（qwen4exp Q4_K_M 三分片，Homebrew llama.cpp 1.1.1 llama-debug）与小模型")
    md.append("（MNN-Pocket-0.3B Q4_1）各 2 个 C01 短样例，每个样例同配置跑两次（独立进程、KV 全新）。")
    md.append("")
    md.append("## 口径说明")
    md.append("")
    md.append("- **logits**：`--save-logits` 导出的 `.bin`（float32，n_vocab 个）。经核实该向量")
    md.append("  恒为**最后一个位置**的 logits（与 n_predict 无关，n_predict=1 与 2 的 .bin 同样大小）。")
    md.append("  视为「选定位置（末 token）分数」。")
    md.append("- **逐层张量**：`--tensor-filter` 匹配层边界张量（计算图短名 attn_norm-N / ffn_norm-N /")
    md.append("  ffn_out-N / embd / result_norm / result_output），比对两次运行的数值块。")
    md.append("- 比对指标：逐位 diff（IEEE754 位不一致计数）、最大绝对误差、最大相对误差。")
    md.append("")
    md.append("## 结果")
    md.append("")
    md.append("| tag | case | logits bit_diff | logits max_abs | logits max_rel | tensors 交集数 | tensor bit_diff | tensor max_abs | tensor max_rel |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lr = r["lres"]
        md.append("| %s | %s | %s | %s | %s | %d | %d | %.3e | %.3e |" % (
            r["tag"], r["case"],
            (lr["bit_diff"] if lr else "n/a"),
            (fmt(lr["max_abs"]) if lr else "n/a"),
            (fmt(lr["max_rel"]) if lr else "n/a"),
            r["tnames"], r["t_bit"], r["t_max_abs"], r["t_max_rel"]))
    md.append("")
    # per-case notes
    for r in rows:
        md.append("### %s / %s" % (r["tag"], r["case"]))
        lr = r["lres"]
        if lr:
            md.append("- logits：n=%d，逐位不一致 %d，max_abs=%s，max_rel=%s" % (
                lr["n"], lr["bit_diff"], fmt(lr["max_abs"]), fmt(lr["max_rel"])))
        md.append("- 逐层张量：交集 %d 个，仅 r1 有 %s，仅 r2 有 %s，逐位不一致 %d/%d，max_abs=%s，max_rel=%s" % (
            r["tnames"], r["t_only1"] or "无", r["t_only2"] or "无", r["t_bit"], r["t_n"],
            fmt(r["t_max_abs"]), fmt(r["t_max_rel"])))
        md.append("")
    out = OUT or os.path.join(RUN, "determinism.md")
    open(out, "w").write("\n".join(md))
    print("\n".join(md))
    print("\nWROTE", out)

if __name__ == "__main__":
    main()
