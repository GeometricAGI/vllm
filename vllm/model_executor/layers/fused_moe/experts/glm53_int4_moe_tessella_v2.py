"""A new vllm.model_executor.layers.fused_moe.experts.marlin_moe:MarlinExperts.apply, put in its place by the vLLM plugin: new Python that calls new Tessella kernels.

Decode path (4 <= m <= DECODE_MAX): Tessella kernels read Marlin's repacked INT4 weights directly.
  route   : one CTA builds per-expert pair lists (no host sync), the active-expert list and its count.
  gemm(1) : per (active expert, 64-row tile of gate + the matching up tile) the gate/up GEMV with mma.sync
            m16n8k16 (weights as A, eight tokens as B), split-K over the CTA's warps, then the clamped SwiGLU.
  gemm(2) : the same for the down projection, times the router weight, one bf16 row per (token, slot).
  reduce  : the top-8 sum into `output`.
From FUSED_MIN_M tokens, gemm(1) and gemm(2) run as one persistent kernel.
Prefill path (m >= pf_PREFILL_MIN_M): a route kernel, then tcgen05 grouped GEMMs per expert (a second variant
from pfb_MIN_M tokens), then the top-8 sum. It uses `output` as scratch for its routing table until the sum.
Other m (1-3, 129-511) and calls with LoRA or a post-GEMM2 hook fall back to the engine's fused_marlin_moe.
"""

import torch
from tessella import nvidia as ts  # noqa: F401

from vllm.model_executor.layers.fused_moe.experts.marlin_moe import *  # noqa: F401,F403

E, TOPK, HIDDEN, INTER, GROUP = 288, 8, 4096, 2048, 128
N1 = 2 * INTER
DECODE_MAX = 128
FUSED_MIN_M = 16  # below this the separate GEMM1/GEMM2 kernels are faster (m8)
TARGET = "sm103a"
SMS = 148
WARPS = 8
THREADS = WARPS * 32
GEMM_CTAS = SMS * 3
ROUTE_THREADS = 1024
XCTAS = 16
REDUCE_CTAS = SMS * 2
REDUCE_THREADS = 256
LIMIT = 10.0
LOG2E = 1.4426950408889634

MASK = 0x000F000F
MAGIC = 0x43004300  # bf16 (128, 128)
ONES = 0x3F803F80  # bf16 (1, 1)


MASK_HI = 0x00F000F0
MAGIC16 = 0x64006400  # fp16 (1024, 1024)
CORR_LO = 0x80088008  # fp16 (-8 * 2^-24) subnormal
CORR_HI = 0x80808080  # fp16 (-128 * 2^-24) subnormal


@ts.inline
def _dequant(word, mask, mask_hi, magic):
    """A lane's Marlin word -> the m16k16 A fragment in fp16: 1024 + code for k < 8 of the 16-K step,
    1024 + 16 code for k >= 8 (whose inputs are prescaled by 1/16)."""
    v = ts.ops.shift_right(word, 8, dtype="u32")
    r0 = ts.ops.bit_and(word, mask)
    r1 = ts.ops.bit_and(v, mask)
    r2 = ts.ops.bit_and(word, mask_hi)
    r3 = ts.ops.bit_and(v, mask_hi)
    return (
        ts.ops.bitcast(r0, "f16x2"),
        ts.ops.bitcast(r1, "f16x2"),
        ts.ops.bitcast(r2, "f16x2"),
        ts.ops.bitcast(r3, "f16x2"),
    )


def _route_launcher():
    @ts.kernel(reqntid=(ROUTE_THREADS, 1, 1))
    def kernel(ids, cnt, atoms, natoms, rows, x, xh, ctl, m):
        if ts.arch.block_idx_x() > 0:
            # fp16 copy of x, the upper 8 of every 16 K prescaled by 1/16
            u = (ts.arch.block_idx_x() - 1) * ROUTE_THREADS + ts.arch.thread_idx_x()
            units = m * (HIDDEN // 8)
            while u < units:
                vals = ts.gmem.load("u32", ts.ops.mad_wide(u, 16, x), width=4)
                sc = ts.ops.select((u & 1) == 1, 0.0625, 1.0)
                words = []
                for i in range(4):
                    lo, hi = ts.ops.unpack(ts.ops.bitcast(vals[i], "bf16x2"))
                    words.append(
                        ts.ops.bitcast(
                            ts.ops.pack((lo * sc, hi * sc), dtype="f16"), "u32"
                        )
                    )
                ts.gmem.store(
                    ts.ops.mad_wide(u, 16, xh), tuple(words), dtype="u32", width=4
                )
                u = u + XCTAS * ROUTE_THREADS
            return
        alloc = ts.shared_allocator()
        scnt = alloc.allocate(ts.sv("u32", 320))
        tid = ts.arch.thread_idx_x()
        if tid < CTL:
            ts.gmem.store(ts.ops.mad_wide(tid, 4, ctl), tid - tid, dtype="u32")
        if tid < 320:
            ts.shared.store(scnt.element_addr(tid), tid - tid, dtype="u32")
        ts.sync.sync_threads()
        pairs = m * TOPK
        p = tid
        while p < pairs:
            e = ts.gmem.load("u32", ts.ops.mad_wide(p, 4, ids))
            if e < E:
                slot = ts.shared.atomic(scnt.element_addr(e), 1, dtype="u32", op="add")
                ts.gmem.store(ts.ops.mad_wide(e * m + slot, 4, rows), p, dtype="u32")
            p = p + ROUTE_THREADS
        ts.sync.sync_threads()
        if tid < E:
            c = ts.shared.load("u32", scnt.element_addr(tid))
            ts.gmem.store(ts.ops.mad_wide(tid, 4, cnt), c, dtype="u32")
            if c > 0:
                na = (c + 7) >> 3
                base = ts.shared.atomic(
                    scnt.element_addr(300), na, dtype="u32", op="add"
                )
                for i in ts.range(na):
                    ts.gmem.store(
                        ts.ops.mad_wide(base + i, 4, atoms), tid * 256 + i, dtype="u32"
                    )
        ts.sync.sync_threads()
        if tid == 0:
            ts.gmem.store(
                natoms, ts.shared.load("u32", scnt.element_addr(300)), dtype="u32"
            )

    @ts.jit
    def launch(ids, cnt, atoms, natoms, rows, x, xh, ctl, m, stream):
        kernel(ids, cnt, atoms, natoms, rows, x, xh, ctl, m).launch(
            grid=1 + XCTAS, block=ROUTE_THREADS, stream=stream
        )

    return launch


CW = 4  # consumer warps: one 64-row gate tile + its up tile each
CHUNKS = 32 // CW  # chunks of an (expert, atom)
STAGES = 2
PIECE = CW * 512  # bytes of one 16-K row of a chunk's gate (or up) tiles
STAGE_W = 16 * PIECE  # 8 rows x (gate, up)
STAGE_S = 2 * CW * 128  # the group's scales of the chunk's gate and up tiles
STAGE_B = STAGE_W + STAGE_S
G_THREADS = (CW + 1) * 32
G_SHARED = STAGES * STAGE_B + 64
F_SHARED = STAGES * STAGE_B + 128


def _gemm_launcher(kind):
    gate_up = kind == 1
    K = HIDDEN if gate_up else INTER
    NT = N1 // 64
    GROUPS = K // GROUP
    EXPERT_BYTES = (K // 16) * NT * 512

    @ts.kernel(reqntid=(G_THREADS, 1, 1), min_blocks_per_sm=1)
    def kernel(w, s, x, cnt, atoms, natoms, rows, tw, out, m):
        alloc = ts.dynamic_shared_allocator(G_SHARED)
        ring = alloc.allocate(ts.sv("u32", STAGES * STAGE_B // 4), alignment=128)
        full = alloc.mbarrier_array(STAGES)
        empty = alloc.mbarrier_array(STAGES)
        tid = ts.arch.thread_idx_x()
        warp = tid >> 5
        lane = tid & 31
        cta = ts.arch.block_idx_x()
        if tid == 0:
            full.init(1)
            empty.init(CW * 32)
            ts.mbarrier.init_fence()
        ts.sync.sync_threads()
        nitems = ts.gmem.load("u32", natoms) * CHUNKS
        mine = (nitems + (GEMM_CTAS - 1) - cta) // GEMM_CTAS
        rsm = ring.smem_u32
        if warp == CW:
            if lane == 0:
                uses = cta - cta
                for it in ts.range(mine):
                    item = cta + it * GEMM_CTAS
                    ent = ts.gmem.load("u32", ts.ops.mad_wide(item >> 3, 4, atoms))
                    e = ent >> 8
                    c = item & 7
                    wbase = ts.ops.mad_wide(e, EXPERT_BYTES, w)
                    for g in ts.range(GROUPS):
                        stage = uses & (STAGES - 1)
                        empty.at(stage, phase=((uses >> 1) & 1) ^ 1).wait()
                        ready = full.at(stage)
                        ready.expect_tx(STAGE_B)
                        dst = rsm + stage * STAGE_B
                        for r in range(8):
                            for hh in range(2):
                                src = ts.ops.mad_wide(
                                    ((g * 8 + r) * NT + hh * 32 + c * CW) * 512,
                                    1,
                                    wbase,
                                )
                                ts.tma.load_async_bytes(
                                    dst + (2 * r + hh) * PIECE, src, PIECE, ready
                                )
                        for hh in range(2):
                            ssrc = ts.ops.mad_wide(
                                (e * GROUPS + g) * N1 + hh * INTER + c * CW * 64, 2, s
                            )
                            ts.tma.load_async_bytes(
                                dst + STAGE_W + hh * (CW * 128), ssrc, CW * 128, ready
                            )
                        uses = uses + 1
        else:
            g8 = lane >> 2
            q = lane & 3
            mask = ts.ops.constant(MASK, dtype="u32")
            mask_hi = ts.ops.constant(MASK_HI, dtype="u32")
            magic = ts.ops.constant(MAGIC16, dtype="u32")
            clo = ts.ops.bitcast(ts.ops.constant(CORR_LO, dtype="u32"), "f16x2")
            chi = ts.ops.bitcast(ts.ops.constant(CORR_HI, dtype="u32"), "f16x2")
            zero = ts.ops.constant(0.0, dtype="f32")
            wl = rsm + warp * 512 + lane * 16
            sl = rsm + STAGE_W + warp * 128 + g8 * 16
            uses = cta - cta
            for it in ts.range(mine):
                item = cta + it * GEMM_CTAS
                ent = ts.gmem.load("u32", ts.ops.mad_wide(item >> 3, 4, atoms))
                e = ent >> 8
                atom = ent & 255
                c = item & 7
                count = ts.gmem.load("u32", ts.ops.mad_wide(e, 4, cnt))
                j = ts.minimum(atom * 8 + g8, count - 1, dtype="u32")
                pj = ts.gmem.load("u32", ts.ops.mad_wide(e * m + j, 4, rows))
                xrow = (pj >> 3) if gate_up else pj
                xb = ts.ops.mad_wide(xrow * K + 2 * q, 2, x)
                total = [[zero, zero, zero, zero] for _ in range(8)]
                for g in ts.range(GROUPS):
                    xg = ts.ops.mad_wide(g, GROUP * 2, xb)
                    xs = []
                    for step in range(8):
                        b0 = ts.gmem.load("u32", xg, byte_offset=step * 32)
                        b1 = ts.gmem.load("u32", xg, byte_offset=step * 32 + 16)
                        xs.append(
                            (ts.ops.bitcast(b0, "f16x2"), ts.ops.bitcast(b1, "f16x2"))
                        )
                    stage = uses & (STAGES - 1)
                    full.at(stage, phase=(uses >> 1) & 1).wait()
                    sb = stage * STAGE_B
                    corr = (zero, zero, zero, zero)
                    for step in range(8):
                        corr = ts.warp.mma_m16n8k16(
                            (clo, clo, chi, chi), xs[step], corr, dtype="f16"
                        )
                    acc = [[corr[i] for i in range(4)] for _ in range(8)]
                    for step in range(8):
                        wg = ts.shared.load(
                            "u32", wl + sb + (2 * step) * PIECE, width=4
                        )
                        wu = ts.shared.load(
                            "u32", wl + sb + (2 * step + 1) * PIECE, width=4
                        )
                        bb = xs[step]
                        for st in range(4):
                            d = ts.warp.mma_m16n8k16(
                                _dequant(wg[st], mask, mask_hi, magic),
                                bb,
                                tuple(acc[st]),
                                dtype="f16",
                            )
                            acc[st] = [d[i] for i in range(4)]
                            d = ts.warp.mma_m16n8k16(
                                _dequant(wu[st], mask, mask_hi, magic),
                                bb,
                                tuple(acc[4 + st]),
                                dtype="f16",
                            )
                            acc[4 + st] = [d[i] for i in range(4)]
                    sg = ts.shared.load("u32", sl + sb, width=4)
                    su = ts.shared.load("u32", sl + sb + CW * 128, width=4)
                    empty.at(stage).arrive()
                    uses = uses + 1
                    for st in range(8):
                        sw = sg[st] if st < 4 else su[st - 4]
                        lo, hi = ts.ops.unpack(ts.ops.bitcast(sw, "bf16x2"))
                        for i in range(4):
                            sc = lo if i < 2 else hi
                            total[st][i] = ts.fma(acc[st][i], sc, total[st][i])
                tile = c * CW + warp
                for i in range(4):
                    col = atom * 8 + 2 * q + (i & 1)
                    if col < count:
                        pair = ts.gmem.load(
                            "u32", ts.ops.mad_wide(e * m + col, 4, rows)
                        )
                        if not gate_up:
                            wt = ts.gmem.load("f32", ts.ops.mad_wide(pair, 4, tw))
                        for st in range(4):
                            row = tile * 64 + st * 16 + g8 + 8 * (i >> 1)
                            gsum = total[st][i] * 16777216.0
                            usum = total[4 + st][i] * 16777216.0
                            if gate_up:
                                gb, ub = ts.ops.unpack(
                                    ts.ops.pack((gsum, usum), dtype="bf16")
                                )
                                gb = ts.minimum(gb, LIMIT)
                                ub = ts.maximum(ts.minimum(ub, LIMIT), -LIMIT)
                                sig = 1.0 / (1.0 + ts.exp2(gb * (-LOG2E)))
                                hv = gb * sig * ub
                                hb, _ = ts.ops.unpack(
                                    ts.ops.pack((hv, hv), dtype="bf16")
                                )
                                if (i >> 1) == 1:
                                    hb = hb * 0.0625
                                hp = ts.ops.pack((hb, hb), dtype="f16")
                                ts.gmem.store(
                                    ts.ops.mad_wide(pair * INTER + row, 2, out),
                                    ts.ops.convert(
                                        ts.ops.bitcast(hp, "u32"),
                                        dtype="u16",
                                        source="u32",
                                    ),
                                    dtype="u16",
                                )
                            else:
                                yw = ts.ops.bitcast(
                                    ts.ops.pack((gsum * wt, usum * wt), dtype="bf16"),
                                    "u32",
                                )
                                ts.gmem.store(
                                    ts.ops.mad_wide(pair * HIDDEN + row, 2, out),
                                    ts.ops.convert(yw, dtype="u16", source="u32"),
                                    dtype="u16",
                                )
                                ts.gmem.store(
                                    ts.ops.mad_wide(
                                        pair * HIDDEN + INTER + row, 2, out
                                    ),
                                    ts.ops.convert(
                                        ts.ops.shift_right(yw, 16, dtype="u32"),
                                        dtype="u16",
                                        source="u32",
                                    ),
                                    dtype="u16",
                                )

    @ts.jit
    def launch(w, s, x, cnt, atoms, natoms, rows, tw, out, m, stream):
        kernel(w, s, x, cnt, atoms, natoms, rows, tw, out, m).launch(
            grid=GEMM_CTAS, block=G_THREADS, shared_memory=G_SHARED, stream=stream
        )

    return launch


CTL = 520  # ctl words: [0] work queue, [8 + a] done count of atom a


def _fused_launcher():
    """GEMM1 (gate/up + SwiGLU) and GEMM2 (down x router weight) in one persistent kernel.

    Items 0..8A-1 are GEMM1 chunks, 8A..16A-1 GEMM2 chunks, handed out in that order by a global atomic counter,
    so every GEMM1 chunk is taken before any GEMM2 chunk and a GEMM2 chunk only waits on chunks being worked.
    A GEMM2 chunk's consumers wait until its atom's 8 GEMM1 chunks (CW warps each) have released their rows.
    """
    EB1 = (HIDDEN // 16) * 64 * 512
    EB2 = (INTER // 16) * 64 * 512
    G1 = HIDDEN // GROUP
    G2 = INTER // GROUP
    DONE = CHUNKS * CW

    @ts.kernel(reqntid=(G_THREADS, 1, 1), min_blocks_per_sm=1)
    def kernel(w1, s1, w2, s2, xh, h, cnt, atoms, natoms, rows, tw, y, ctl, m):
        alloc = ts.dynamic_shared_allocator(F_SHARED)
        ring = alloc.allocate(ts.sv("u32", STAGES * STAGE_B // 4), alignment=128)
        hdr = alloc.allocate(ts.sv("u32", 4 * STAGES), alignment=16)
        full = alloc.mbarrier_array(STAGES)
        empty = alloc.mbarrier_array(STAGES)
        tid = ts.arch.thread_idx_x()
        warp = tid >> 5
        lane = tid & 31
        if tid == 0:
            full.init(1)
            empty.init(CW * 32)
            ts.mbarrier.init_fence()
        ts.sync.sync_threads()
        n1 = ts.gmem.load("u32", natoms) * CHUNKS
        nall = n1 * 2
        rsm = ring.smem_u32
        if warp == CW:
            if lane == 0:
                uses = tid - tid
                item = ts.gmem.atomic(
                    ctl, 1, dtype="u32", op="add", order="relaxed", scope="gpu"
                )
                while item < nall:
                    is1 = item < n1
                    li = ts.ops.select(is1, item, item - n1)
                    ent = ts.gmem.load("u32", ts.ops.mad_wide(li >> 3, 4, atoms))
                    e = ent >> 8
                    c = li & 7
                    groups = ts.ops.select(is1, G1, G2)
                    wb1 = ts.ops.mad_wide(e, EB1, w1)
                    wb2 = ts.ops.mad_wide(e, EB2, w2)
                    wbase = ts.ops.select(is1, wb1, wb2)
                    sb1 = ts.ops.mad_wide(e * (G1 * N1) + c * CW * 64, 2, s1)
                    sb2 = ts.ops.mad_wide(e * (G2 * N1) + c * CW * 64, 2, s2)
                    sbase = ts.ops.select(is1, sb1, sb2)
                    for g in ts.range(groups):
                        stage = uses & (STAGES - 1)
                        empty.at(stage, phase=((uses >> 1) & 1) ^ 1).wait()
                        ts.shared.store(hdr.element_addr(stage * 4), item, dtype="u32")
                        ready = full.at(stage)
                        ready.expect_tx(STAGE_B)
                        dst = rsm + stage * STAGE_B
                        for r in range(8):
                            for hh in range(2):
                                src = ts.ops.mad_wide(
                                    ((g * 8 + r) * 64 + hh * 32 + c * CW) * 512,
                                    1,
                                    wbase,
                                )
                                ts.tma.load_async_bytes(
                                    dst + (2 * r + hh) * PIECE, src, PIECE, ready
                                )
                        for hh in range(2):
                            ssrc = ts.ops.mad_wide(g * N1 + hh * INTER, 2, sbase)
                            ts.tma.load_async_bytes(
                                dst + STAGE_W + hh * (CW * 128), ssrc, CW * 128, ready
                            )
                        uses = uses + 1
                    item = ts.gmem.atomic(
                        ctl, 1, dtype="u32", op="add", order="relaxed", scope="gpu"
                    )
                stage = uses & (STAGES - 1)
                empty.at(stage, phase=((uses >> 1) & 1) ^ 1).wait()
                ts.shared.store(hdr.element_addr(stage * 4), nall, dtype="u32")
                full.at(stage).expect_tx(0)
        else:
            g8 = lane >> 2
            q = lane & 3
            mask = ts.ops.constant(MASK, dtype="u32")
            mask_hi = ts.ops.constant(MASK_HI, dtype="u32")
            magic = ts.ops.constant(MAGIC16, dtype="u32")
            clo = ts.ops.bitcast(ts.ops.constant(CORR_LO, dtype="u32"), "f16x2")
            chi = ts.ops.bitcast(ts.ops.constant(CORR_HI, dtype="u32"), "f16x2")
            zero = ts.ops.constant(0.0, dtype="f32")
            wl = rsm + warp * 512 + lane * 16
            sl = rsm + STAGE_W + warp * 128 + g8 * 16
            uses = tid - tid
            full.at(0, phase=0).wait()
            item = ts.shared.load("u32", hdr.element_addr(0))
            while item < nall:
                is1 = item < n1
                li = ts.ops.select(is1, item, item - n1)
                ent = ts.gmem.load("u32", ts.ops.mad_wide(li >> 3, 4, atoms))
                e = ent >> 8
                atom = ent & 255
                c = li & 7
                groups = ts.ops.select(is1, G1, G2)
                count = ts.gmem.load("u32", ts.ops.mad_wide(e, 4, cnt))
                j = ts.minimum(atom * 8 + g8, count - 1, dtype="u32")
                pj = ts.gmem.load("u32", ts.ops.mad_wide(e * m + j, 4, rows))
                xb1 = ts.ops.mad_wide((pj >> 3) * HIDDEN + 2 * q, 2, xh)
                xb2 = ts.ops.mad_wide(pj * INTER + 2 * q, 2, h)
                xb = ts.ops.select(is1, xb1, xb2)
                if item >= n1:
                    ts.gmem.wait(
                        ts.ops.mad_wide(8 + (li >> 3), 4, ctl),
                        DONE,
                        dtype="u32",
                        comparison="ge",
                        order="acquire",
                        scope="gpu",
                    )
                total = [[zero, zero, zero, zero] for _ in range(8)]
                for g in ts.range(groups):
                    xg = ts.ops.mad_wide(g, GROUP * 2, xb)
                    xs = []
                    for step in range(8):
                        b0 = ts.gmem.load("u32", xg, byte_offset=step * 32)
                        b1 = ts.gmem.load("u32", xg, byte_offset=step * 32 + 16)
                        xs.append(
                            (ts.ops.bitcast(b0, "f16x2"), ts.ops.bitcast(b1, "f16x2"))
                        )
                    stage = uses & (STAGES - 1)
                    full.at(stage, phase=(uses >> 1) & 1).wait()
                    sb = stage * STAGE_B
                    corr = (zero, zero, zero, zero)
                    for step in range(8):
                        corr = ts.warp.mma_m16n8k16(
                            (clo, clo, chi, chi), xs[step], corr, dtype="f16"
                        )
                    acc = [[corr[i] for i in range(4)] for _ in range(8)]
                    for step in range(8):
                        wg = ts.shared.load(
                            "u32", wl + sb + (2 * step) * PIECE, width=4
                        )
                        wu = ts.shared.load(
                            "u32", wl + sb + (2 * step + 1) * PIECE, width=4
                        )
                        bb = xs[step]
                        for st in range(4):
                            d = ts.warp.mma_m16n8k16(
                                _dequant(wg[st], mask, mask_hi, magic),
                                bb,
                                tuple(acc[st]),
                                dtype="f16",
                            )
                            acc[st] = [d[i] for i in range(4)]
                            d = ts.warp.mma_m16n8k16(
                                _dequant(wu[st], mask, mask_hi, magic),
                                bb,
                                tuple(acc[4 + st]),
                                dtype="f16",
                            )
                            acc[4 + st] = [d[i] for i in range(4)]
                    sg = ts.shared.load("u32", sl + sb, width=4)
                    su = ts.shared.load("u32", sl + sb + CW * 128, width=4)
                    empty.at(stage).arrive()
                    uses = uses + 1
                    for st in range(8):
                        sw = sg[st] if st < 4 else su[st - 4]
                        lo, hi = ts.ops.unpack(ts.ops.bitcast(sw, "bf16x2"))
                        for i in range(4):
                            sc = lo if i < 2 else hi
                            total[st][i] = ts.fma(acc[st][i], sc, total[st][i])
                tile = c * CW + warp
                for i in range(4):
                    col = atom * 8 + 2 * q + (i & 1)
                    if col < count:
                        pair = ts.gmem.load(
                            "u32", ts.ops.mad_wide(e * m + col, 4, rows)
                        )
                        if is1:
                            for st in range(4):
                                row = tile * 64 + st * 16 + g8 + 8 * (i >> 1)
                                gsum = total[st][i] * 16777216.0
                                usum = total[4 + st][i] * 16777216.0
                                gb, ub = ts.ops.unpack(
                                    ts.ops.pack((gsum, usum), dtype="bf16")
                                )
                                gb = ts.minimum(gb, LIMIT)
                                ub = ts.maximum(ts.minimum(ub, LIMIT), -LIMIT)
                                sig = 1.0 / (1.0 + ts.exp2(gb * (-LOG2E)))
                                hv = gb * sig * ub
                                hb, _ = ts.ops.unpack(
                                    ts.ops.pack((hv, hv), dtype="bf16")
                                )
                                if (i >> 1) == 1:
                                    hb = hb * 0.0625
                                hp = ts.ops.pack((hb, hb), dtype="f16")
                                ts.gmem.store(
                                    ts.ops.mad_wide(pair * INTER + row, 2, h),
                                    ts.ops.convert(
                                        ts.ops.bitcast(hp, "u32"),
                                        dtype="u16",
                                        source="u32",
                                    ),
                                    dtype="u16",
                                )
                        else:
                            wt = ts.gmem.load("f32", ts.ops.mad_wide(pair, 4, tw))
                            for st in range(4):
                                row = tile * 64 + st * 16 + g8 + 8 * (i >> 1)
                                gsum = total[st][i] * 16777216.0
                                usum = total[4 + st][i] * 16777216.0
                                yw = ts.ops.bitcast(
                                    ts.ops.pack((gsum * wt, usum * wt), dtype="bf16"),
                                    "u32",
                                )
                                ts.gmem.store(
                                    ts.ops.mad_wide(pair * HIDDEN + row, 2, y),
                                    ts.ops.convert(yw, dtype="u16", source="u32"),
                                    dtype="u16",
                                )
                                ts.gmem.store(
                                    ts.ops.mad_wide(pair * HIDDEN + INTER + row, 2, y),
                                    ts.ops.convert(
                                        ts.ops.shift_right(yw, 16, dtype="u32"),
                                        dtype="u16",
                                        source="u32",
                                    ),
                                    dtype="u16",
                                )
                if is1:
                    ts.sync.sync_warp()
                    if lane == 0:
                        ts.sync.fence_acq_rel_gpu()
                        ts.gmem.atomic(
                            ts.ops.mad_wide(8 + (li >> 3), 4, ctl),
                            1,
                            dtype="u32",
                            op="add",
                            order="release",
                            scope="gpu",
                        )
                stage = uses & (STAGES - 1)
                full.at(stage, phase=(uses >> 1) & 1).wait()
                item = ts.shared.load("u32", hdr.element_addr(stage * 4))

    @ts.jit
    def launch(w1, s1, w2, s2, xh, h, cnt, atoms, natoms, rows, tw, y, ctl, m, stream):
        kernel(w1, s1, w2, s2, xh, h, cnt, atoms, natoms, rows, tw, y, ctl, m).launch(
            grid=GEMM_CTAS, block=G_THREADS, shared_memory=F_SHARED, stream=stream
        )

    return launch


def _reduce_launcher():
    @ts.kernel(reqntid=(REDUCE_THREADS, 1, 1))
    def kernel(ids, y, out, m):
        units = m * (HIDDEN // 8)
        u = ts.arch.block_idx_x() * REDUCE_THREADS + ts.arch.thread_idx_x()
        zero = ts.ops.constant(0.0, dtype="f32")
        while u < units:
            t = u >> 9
            c = (u & 511) * 8
            accs = [zero] * 8
            for sl in range(TOPK):
                e = ts.gmem.load("u32", ts.ops.mad_wide(t * TOPK + sl, 4, ids))
                if e < E:
                    vals = ts.gmem.load(
                        "u32",
                        ts.ops.mad_wide((t * TOPK + sl) * HIDDEN + c, 2, y),
                        width=4,
                    )
                    for i in range(4):
                        lo, hi = ts.ops.unpack(ts.ops.bitcast(vals[i], "bf16x2"))
                        accs[2 * i] = accs[2 * i] + lo
                        accs[2 * i + 1] = accs[2 * i + 1] + hi
            words = tuple(
                ts.ops.bitcast(
                    ts.ops.pack((accs[2 * i], accs[2 * i + 1]), dtype="bf16"), "u32"
                )
                for i in range(4)
            )
            ts.gmem.store(
                ts.ops.mad_wide(t * HIDDEN + c, 2, out), words, dtype="u32", width=4
            )
            u = u + REDUCE_CTAS * REDUCE_THREADS

    @ts.jit
    def launch(ids, y, out, m, stream):
        kernel(ids, y, out, m).launch(
            grid=REDUCE_CTAS, block=REDUCE_THREADS, stream=stream
        )

    return launch


_PROGRAMS = {}


def _program(name):
    prog = _PROGRAMS.get(name)
    if prog is None:
        p = ts.KernelArgument.pointer(0)
        u = ts.KernelArgument("u32", 1)
        if name == "route":
            prog = ts.compile(
                _route_launcher(), p, p, p, p, p, p, p, p, u, 0, target=TARGET
            )
        elif name == "fused":
            prog = ts.compile(
                _fused_launcher(),
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                p,
                u,
                0,
                target=TARGET,
            )
        elif name == "reduce":
            prog = ts.compile(_reduce_launcher(), p, p, p, u, 0, target=TARGET)
        else:
            kind = 1 if name == "gemm1" else 2
            prog = ts.compile(
                _gemm_launcher(kind), p, p, p, p, p, p, p, p, p, u, 0, target=TARGET
            )
        _PROGRAMS[name] = prog
    return prog


def moe_route(
    topk_ids: torch.Tensor,
    cnt: torch.Tensor,
    act: torch.Tensor,
    nact: torch.Tensor,
    rows: torch.Tensor,
    x: torch.Tensor,
    xh: torch.Tensor,
    ctl: torch.Tensor,
    m: int,
) -> None:
    _program("route")(
        topk_ids, cnt, act, nact, rows, x, xh, ctl, m, torch.cuda.current_stream()
    )


def moe_fused(
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    xh: torch.Tensor,
    h: torch.Tensor,
    cnt: torch.Tensor,
    act: torch.Tensor,
    nact: torch.Tensor,
    rows: torch.Tensor,
    tw: torch.Tensor,
    y: torch.Tensor,
    ctl: torch.Tensor,
    m: int,
) -> None:
    _program("fused")(
        w1,
        s1,
        w2,
        s2,
        xh,
        h,
        cnt,
        act,
        nact,
        rows,
        tw,
        y,
        ctl,
        m,
        torch.cuda.current_stream(),
    )


def moe_gemm1(
    w: torch.Tensor,
    s: torch.Tensor,
    x: torch.Tensor,
    cnt: torch.Tensor,
    act: torch.Tensor,
    nact: torch.Tensor,
    rows: torch.Tensor,
    tw: torch.Tensor,
    out: torch.Tensor,
    m: int,
) -> None:
    _program("gemm1")(
        w, s, x, cnt, act, nact, rows, tw, out, m, torch.cuda.current_stream()
    )


def moe_gemm2(
    w: torch.Tensor,
    s: torch.Tensor,
    x: torch.Tensor,
    cnt: torch.Tensor,
    act: torch.Tensor,
    nact: torch.Tensor,
    rows: torch.Tensor,
    tw: torch.Tensor,
    out: torch.Tensor,
    m: int,
) -> None:
    _program("gemm2")(
        w, s, x, cnt, act, nact, rows, tw, out, m, torch.cuda.current_stream()
    )


def moe_reduce(
    topk_ids: torch.Tensor, y: torch.Tensor, out: torch.Tensor, m: int
) -> None:
    _program("reduce")(topk_ids, y, out, m, torch.cuda.current_stream())


# ---- Tessella prefill path ----

pf_E_ = 288
pf_TOPK_ = 8
pf_HID = 4096
pf_INT_ = 2048
pf_SM = 148
pf_RT = 1024  # route kernel threads
pf_RU = 8  # route: independent loads in flight per thread


def pf__route_kernel(sh=7):
    mbr = 1 << sh

    @ts.kernel(reqntid=(pf_RT, 1, 1))
    def kernel(meta, ids, m8, blk_off, pos_off, rp_off):
        alloc = ts.shared_allocator()
        cnt = alloc.allocate(ts.tiles.sv("u32", 320))
        off = alloc.allocate(ts.tiles.sv("u32", 320))
        bst = alloc.allocate(ts.tiles.sv("u32", 320))
        tid = ts.arch.thread_idx_x()
        if tid < 320:
            ts.shared.store(cnt.smem_u32 + tid * 4, 0, dtype="u32")
        ts.sync.sync_threads()
        p = tid
        while p < m8:
            es = []
            for u in range(pf_RU):
                pu = ts.minimum(p + u * pf_RT, m8 - 1, dtype="u32")
                es.append(ts.gmem.load("u32", ts.ops.mad_wide(pu, 4, ids)))
            for u in range(pf_RU):
                pu = p + u * pf_RT
                if pu < m8:
                    if es[u] < pf_E_:  # unsigned compare: padded ids (-1) are skipped
                        r = ts.shared.atomic(
                            cnt.smem_u32 + es[u] * 4, 1, dtype="u32", op="add"
                        )
                        ts.gmem.store(
                            ts.ops.mad_wide(pos_off + pu, 4, meta), r, dtype="u32"
                        )
            p = p + pf_RU * pf_RT
        ts.sync.sync_threads()
        if tid == 0:
            run = tid * 0
            brun = tid * 0
            for e2 in ts.range(pf_E_, kind="dynamic", unroll=1):
                c = ts.shared.load("u32", cnt.smem_u32 + e2 * 4)
                ts.shared.store(off.smem_u32 + e2 * 4, run, dtype="u32")
                ts.shared.store(bst.smem_u32 + e2 * 4, brun, dtype="u32")
                run = run + c
                brun = brun + ((c + (mbr - 1)) >> sh)
            ts.gmem.store(ts.ops.mad_wide(0, 4, meta), brun, dtype="u32")
        ts.sync.sync_threads()
        if tid < pf_E_:
            c = ts.shared.load("u32", cnt.smem_u32 + tid * 4)
            o = ts.shared.load("u32", off.smem_u32 + tid * 4)
            b0 = ts.shared.load("u32", bst.smem_u32 + tid * 4)
            nb = (c + (mbr - 1)) >> sh
            b = tid * 0
            while b < nb:
                a = ts.ops.mad_wide(blk_off + (b0 + b) * 4, 4, meta)
                ts.gmem.store(a, (tid, o + b * mbr, o + c, tid), dtype="u32", width=4)
                b = b + 1
        p = tid
        while p < m8:
            es = []
            rs = []
            for u in range(pf_RU):
                pu = ts.minimum(p + u * pf_RT, m8 - 1, dtype="u32")
                es.append(ts.gmem.load("u32", ts.ops.mad_wide(pu, 4, ids)))
                rs.append(ts.gmem.load("u32", ts.ops.mad_wide(pos_off + pu, 4, meta)))
            for u in range(pf_RU):
                pu = p + u * pf_RT
                if pu < m8:
                    if es[u] < pf_E_:  # unsigned compare: padded ids (-1) are skipped
                        o = ts.shared.load("u32", off.smem_u32 + es[u] * 4)
                        ts.gmem.store(
                            ts.ops.mad_wide(rp_off + o + rs[u], 4, meta),
                            pu,
                            dtype="u32",
                        )
            p = p + pf_RU * pf_RT

    @ts.jit
    def launch(meta, ids, m8, blk_off, pos_off, rp_off, stream):
        kernel(meta, ids, m8, blk_off, pos_off, rp_off).launch(
            grid=1, block=pf_RT, stream=stream
        )

    return launch


pf_MB = 128
pf_NB = 256
pf_KB = 64

pf_STAGES = 2
pf_CTAS_PER_SM = 2
pf_CONV = 8  # converter/epilogue warps
pf_THREADS = (pf_CONV + 1) * 32
pf_A_TILE = ts.st("bf16", pf_MB, pf_KB, swizzle_bytes=128)
pf_B_TILE = ts.st("bf16", pf_NB, pf_KB, swizzle_bytes=128)
pf_ACC_TILE = ts.tt("f32", pf_MB, pf_NB)
pf_FRAG = ts.rt("f32", 32, 32)
pf_TMEM_SLOT = ts.tiles.sv("u32", 16)
pf_SHARED_BYTES = pf_STAGES * (pf_A_TILE.byte_size + pf_B_TILE.byte_size) + 2048
pf_MMA = ts.mma_descriptor(
    d=pf_ACC_TILE,
    a=pf_A_TILE,
    b=pf_B_TILE,
    m=pf_MB,
    n=pf_NB,
    ab_dtype=ts.BF16,
    d_dtype=ts.F32,
    cta_group=1,
    trans_b=False,
)
pf_GRID = pf_SM * pf_CTAS_PER_SM


@ts.inline
def pf__rbf(x):
    w = ts.ops.bitcast(ts.ops.pack((x, x), dtype="bf16"), "u32")
    return ts.ops.bitcast(w << 16, "f32")


def pf__rbf_all(v):
    # every value rounded to bf16 and back, two per cvt
    out = []
    for i in range(len(v) // 2):
        w = ts.ops.bitcast(ts.ops.pack((v[2 * i], v[2 * i + 1]), dtype="bf16"), "u32")
        out.append(ts.ops.bitcast(w << 16, "f32"))
        out.append(ts.ops.bitcast(w & 0xFFFF0000, "f32"))
    return out


def pf__gemm(kind):
    up = kind == "gate_up"
    K = pf_HID if up else pf_INT_
    KSTEPS = K // pf_KB
    NTILES = (pf_INT_ // 128) if up else (pf_HID // pf_NB)  # 16 either way
    NT64 = (
        (2 * pf_INT_ // 64) if up else (pf_HID // 64)
    )  # marlin n-tiles per k16 row: 64
    KT = K // 16  # marlin k16 tiles per expert
    G = K // 128

    @ts.kernel(reqntid=(pf_THREADS, 1, 1), min_blocks_per_sm=pf_CTAS_PER_SM)
    def kernel(out, a_src, wq, sc, meta, tw, blk_off, rp_off):
        allocator = ts.dynamic_shared_allocator(pf_SHARED_BYTES, alignment=1024)
        inputs = allocator.stages(pf_STAGES, A=pf_A_TILE, B=pf_B_TILE)
        tmem_slot = allocator.allocate(pf_TMEM_SLOT)
        tmem_ready = allocator.mbarrier()
        full = allocator.mbarrier_array(pf_STAGES)
        done = allocator.mbarrier_array(pf_STAGES)
        acc_ready = allocator.mbarrier_array(1)
        acc_empty = allocator.mbarrier_array(1)
        thread = ts.arch.thread_idx_x()
        warp = ts.uniform.warp_id()
        lane = ts.arch.lane_id()
        cta = ts.uniform.wrap(ts.arch.block_idx_x())
        if warp == pf_CONV:
            if ts.arch.elect_leader():
                tmem_ready.init(1)
            acc_ready.init(1)
            acc_empty.init(pf_CONV * 32)
            full.init(pf_CONV * 32)
            done.init(1)
            ts.mbarrier.init_fence()
        ts.sync.sync_threads()
        if warp == 0:
            arena = ts.tensor_allocator(cta_group=1, cols=256)
            arena.provision(tmem_slot.smem_u32)
            if thread == 0:
                tmem_ready.arrive()
        nblk = ts.uniform.load("u32", ts.ops.mad_wide(0, 4, meta), readonly=False)
        tasks = nblk * NTILES
        if warp < pf_CONV:
            tmem_ready.wait()
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            acc = ts.tensor_allocator(base, cta_group=1, cols=256).stages(
                1, pf_ACC_TILE
            )[0]
            task = cta
            count = ts.uniform.wrap(0)
            it = ts.uniform.wrap(0)
            wq_l = warp & 3  # k16 tile within the 64-wide stage
            shalf = warp >> 2  # which half of the B tile (n rows 0-127 or 128-255)
            sw = thread & 7
            kk = wq_l * 16 + (lane & 3) * 2
            nl = lane >> 2
            r8 = lane & 7
            qm = lane >> 3
            stm_off = (
                shalf * (128 * 128)
                + ((qm >> 1) * 8 + r8) * 128
                + ((((wq_l * 2) + (qm & 1)) ^ r8) << 4)
            )
            while task < tasks:
                blk = task // NTILES
                nt = task - blk * NTILES
                binfo = ts.gmem.load(
                    "u32", ts.ops.mad_wide(blk_off + blk * 4, 4, meta), width=4
                )
                e = binfo[0]
                row0 = binfo[1]
                rend = binfo[2]
                arows = []
                for p in range(4):
                    crp = ts.minimum(
                        row0 + p * 32 + (thread >> 3), rend - 1, dtype="u32"
                    )
                    if up:
                        prp = ts.gmem.load(
                            "u32", ts.ops.mad_wide(rp_off + crp, 4, meta)
                        )
                        arows.append(ts.ops.mad_wide(prp >> 3, pf_HID * 2, a_src))
                    else:
                        arows.append(ts.ops.mad_wide(crp, pf_INT_ * 2, a_src))
                ach = thread & 7
                aoff = (thread >> 3) * 128 + ((ach ^ ((thread >> 3) & 7)) << 4)
                ntms = []
                for j in range(2):
                    if up:
                        ntms.append(shalf * (pf_INT_ // 64) + nt * 2 + j)
                    else:
                        ntms.append(nt * 4 + shalf * 2 + j)
                wcur = []
                scur = []
                for j in range(2):
                    widx = ((e * KT + wq_l) * NT64 + ntms[j]) * 32 + lane
                    wv = ts.gmem.load("u32", ts.ops.mad_wide(widx, 16, wq), width=4)
                    sv = ts.gmem.load(
                        "u32",
                        ts.ops.mad_wide(
                            (e * G) * (NT64 * 8) + ntms[j] * 8 + nl, 16, sc
                        ),
                        width=4,
                    )
                    wcur.append([wv[0], wv[1], wv[2], wv[3]])
                    scur.append([sv[0], sv[1], sv[2], sv[3]])
                for ks in ts.uniform.range(KSTEPS, kind="dynamic", unroll=1):
                    sr, stage = ts.uniform.divmod_const(it, pf_STAGES)
                    nks = ks + 1 - (ks + 1) // KSTEPS
                    nkt = nks * 4 + wq_l
                    ng = (nks * pf_KB) // 128
                    wnx = []
                    snx = []
                    for j in range(2):
                        widx = ((e * KT + nkt) * NT64 + ntms[j]) * 32 + lane
                        wnx.append(
                            ts.gmem.load("u32", ts.ops.mad_wide(widx, 16, wq), width=4)
                        )
                        snx.append(
                            ts.gmem.load(
                                "u32",
                                ts.ops.mad_wide(
                                    (e * G + ng) * (NT64 * 8) + ntms[j] * 8 + nl, 16, sc
                                ),
                                width=4,
                            )
                        )
                    if it >= pf_STAGES:
                        done.at(stage, phase=(sr & 1) ^ 1).wait()
                    abase = inputs[stage].A.smem_u32 + aoff
                    for p in range(4):
                        ts.cp_async.load(
                            abase + p * 4096,
                            ts.ops.mad_wide(ks * 8 + ach, 16, arows[p]),
                            bytes_=16,
                        )
                    ts.cp_async.commit_group()
                    bst = inputs[stage].B.smem_u32 + stm_off
                    for j in range(2):
                        for w in range(4):
                            word = wcur[j][w]
                            sw2 = scur[j][w]
                            s_n = ts.ops.byte_permute(sw2, sw2, 0x1010)
                            s_n8 = ts.ops.byte_permute(sw2, sw2, 0x3232)
                            vals = []
                            for q, dn, dk in (
                                (0, 0, 0),
                                (1, 0, 8),
                                (2, 8, 0),
                                (3, 8, 8),
                            ):
                                tq = ((word >> (4 * q)) & 0x000F000F) | 0x43004300
                                d = ts.fma(
                                    ts.ops.bitcast(tq, "bf16x2"),
                                    ts.ops.bitcast(tq * 0 + 0x3F803F80, "bf16x2"),
                                    ts.ops.bitcast(tq * 0 + 0xC308C308, "bf16x2"),
                                )
                                vq = ts.fma(
                                    d,
                                    ts.ops.bitcast(s_n if dn == 0 else s_n8, "bf16x2"),
                                    ts.ops.bitcast(tq * 0 + 0x80008000, "bf16x2"),
                                )
                                vals.append(vq)
                            ts.shared.store_matrix(
                                bst + (j * 64 + w * 16) * 128, vals, count=4
                            )
                    for j in range(2):
                        for w in range(4):
                            wcur[j][w] = wnx[j][w]
                            scur[j][w] = snx[j][w]
                    ts.cp_async.wait_group(0)
                    ts.sync.fence_async_shared()
                    full.at(stage).arrive()
                    it = ts.uniform.wrap(it + 1)
                # epilogue
                acc_ready.at(0, phase=count & 1).wait()
                row = row0 + (thread & 127)
                slane = (warp & 3) << 5
                if up:
                    for h in range(2):
                        if shalf == h:
                            for c in range(2):
                                fr = [
                                    ts.tmem.load(
                                        pf_FRAG,
                                        acc,
                                        col_offset=h * 64 + c * 32,
                                        superlane=slane,
                                    ),
                                    ts.tmem.load(
                                        pf_FRAG,
                                        acc,
                                        col_offset=128 + h * 64 + c * 32,
                                        superlane=slane,
                                    ),
                                ]
                                ts.tmem.wait_load()
                                v = []
                                for f in fr:
                                    v.extend(f.regs)
                                v = pf__rbf_all(v)
                                res = []
                                for jj in range(32):
                                    gq = ts.minimum(v[jj], 10.0)
                                    uq = ts.maximum(ts.minimum(v[32 + jj], 10.0), -10.0)
                                    res.append(
                                        ts.silu(gq, implementation=pfb_SILU) * uq
                                    )
                                hw = tuple(
                                    ts.ops.pack(
                                        (res[2 * i], res[2 * i + 1]), dtype="bf16"
                                    )
                                    for i in range(16)
                                )
                                if row < rend:
                                    address = ts.ops.mad_wide(
                                        row * (pf_INT_ // 8) + nt * 16, 16, out
                                    )
                                    for cc in range(4):
                                        ts.gmem.store(
                                            address,
                                            hw[4 * cc : 4 * cc + 4],
                                            dtype="u32",
                                            width=4,
                                            byte_offset=128 * h + 64 * c + 16 * cc,
                                        )
                    ts.sync.fence_before_thread_sync()
                    acc_empty.at(0).arrive()
                else:
                    crow = ts.minimum(row, rend - 1, dtype="u32")
                    pr = ts.gmem.load("u32", ts.ops.mad_wide(rp_off + crow, 4, meta))
                    wt = ts.gmem.load("f32", ts.ops.mad_wide(pr, 4, tw))
                    for h in range(2):
                        if shalf == h:
                            for c in range(4):
                                fr = ts.tmem.load(
                                    pf_FRAG,
                                    acc,
                                    col_offset=h * 128 + c * 32,
                                    superlane=slane,
                                )
                                ts.tmem.wait_load()
                                v = list(fr.regs)
                                hw = tuple(
                                    ts.ops.pack(
                                        (v[2 * i] * wt, v[2 * i + 1] * wt), dtype="bf16"
                                    )
                                    for i in range(16)
                                )
                                if row < rend:
                                    address = ts.ops.mad_wide(
                                        pr * (pf_HID // 8) + nt * 32, 16, out
                                    )
                                    for cc in range(4):
                                        ts.gmem.store(
                                            address,
                                            hw[4 * cc : 4 * cc + 4],
                                            dtype="u32",
                                            width=4,
                                            byte_offset=256 * h + 64 * c + 16 * cc,
                                        )
                    ts.sync.fence_before_thread_sync()
                    acc_empty.at(0).arrive()
                task = ts.uniform.wrap(task + pf_GRID)
                count = ts.uniform.wrap(count + 1)
        elif warp == pf_CONV:
            tmem_ready.wait()
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            acc = ts.tensor_allocator(base, cta_group=1, cols=256).stages(
                1, pf_ACC_TILE
            )[0]
            task = cta
            count = ts.uniform.wrap(0)
            it = ts.uniform.wrap(0)
            while task < tasks:
                if count >= 1:
                    acc_empty.at(0, phase=(count & 1) ^ 1).wait()
                for ks in ts.uniform.range(KSTEPS, kind="dynamic", unroll=1):
                    sr, stage = ts.uniform.divmod_const(it, pf_STAGES)
                    full.at(stage, phase=sr & 1).wait()
                    if ts.arch.elect_leader():
                        ts.group(4).mma_ABt(
                            acc,
                            inputs[stage].A,
                            inputs[stage].B,
                            pf_MMA,
                            a_desc=inputs[stage].A.matrix_descriptor(mn_major=False),
                            b_desc=inputs[stage].B.matrix_descriptor(mn_major=False),
                            accumulate=ks != 0,
                            dst_cta_mask=None,
                        )
                        ts.mma_commit(pf_MMA, done.at(stage), dst_cta_mask=None)
                    it = ts.uniform.wrap(it + 1)
                if ts.arch.elect_leader():
                    ts.mma_commit(pf_MMA, acc_ready.at(0), dst_cta_mask=None)
                task = ts.uniform.wrap(task + pf_GRID)
                count = ts.uniform.wrap(count + 1)
        ts.sync.sync_threads()
        if warp == 0:
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            ts.tensor_allocator(base, cta_group=1, cols=256).deprovision()

    @ts.jit
    def launch(out, a_src, wq, sc, meta, tw, blk_off, rp_off, stream):
        kernel(out, a_src, wq, sc, meta, tw, blk_off, rp_off).launch(
            grid=pf_GRID, block=pf_THREADS, shared_memory=pf_SHARED_BYTES, stream=stream
        )

    return launch


pf_RGRID = pf_SM * 8


# Large prefill: 256-row blocks, one CTA per SM, 16 converter warps; each dequantized B tile feeds two M=128 MMAs
# (two 128x256 accumulators fill the 512 TMEM columns). The second MMA is skipped when a block has <= 128 rows.
pfb_CONV = 16
pfb_THREADS = (pfb_CONV + 2) * 32  # + the MMA warp + the weight producer warp
pfb_STAGES = 3
pfb_WSTAGE_B = (
    16 * 512 + 4 * 128
)  # one k-step's packed weights (4 k16 x 4 n64 chunks) + their group scales
pfb_SHARED_BYTES = (
    pfb_STAGES * (2 * pf_A_TILE.byte_size + pf_B_TILE.byte_size + pfb_WSTAGE_B) + 2048
)
pfb_GRID = pf_SM
pfb_EPI_KS = (
    pfb_STAGES - 2
)  # the previous task's epilogue, once this task's A prefetch has filled the ring
pfb_SILU = "tanh"


def pfb__gemm(kind):
    up = kind == "gate_up"
    K = pf_HID if up else pf_INT_
    KSTEPS = K // pf_KB
    NTILES = (pf_INT_ // 128) if up else (pf_HID // pf_NB)
    NT64 = (2 * pf_INT_ // 64) if up else (pf_HID // 64)
    KT = K // 16
    G = K // 128

    @ts.kernel(reqntid=(pfb_THREADS, 1, 1), min_blocks_per_sm=1)
    def kernel(out, a_src, wq, sc, meta, tw, blk_off, rp_off):
        allocator = ts.dynamic_shared_allocator(pfb_SHARED_BYTES, alignment=1024)
        inputs = allocator.stages(pfb_STAGES, A0=pf_A_TILE, A1=pf_A_TILE, B=pf_B_TILE)
        wring = allocator.allocate(
            ts.sv("u32", pfb_STAGES * pfb_WSTAGE_B // 4), alignment=128
        )
        tmem_slot = allocator.allocate(pf_TMEM_SLOT)
        tmem_ready = allocator.mbarrier()
        full = allocator.mbarrier_array(pfb_STAGES)
        done = allocator.mbarrier_array(pfb_STAGES)
        wfull = allocator.mbarrier_array(pfb_STAGES)
        wempty = allocator.mbarrier_array(pfb_STAGES)
        acc_ready = allocator.mbarrier_array(1)
        acc_empty = allocator.mbarrier_array(1)
        thread = ts.arch.thread_idx_x()
        warp = ts.uniform.warp_id()
        lane = ts.arch.lane_id()
        cta = ts.uniform.wrap(ts.arch.block_idx_x())
        if warp == pfb_CONV:
            if ts.arch.elect_leader():
                tmem_ready.init(1)
            acc_ready.init(1)
            acc_empty.init(pfb_CONV * 32)
            full.init(pfb_CONV * 32)
            done.init(1)
            wfull.init(1)
            wempty.init(pfb_CONV * 32)
            ts.mbarrier.init_fence()
        ts.sync.sync_threads()
        if warp == 0:
            arena = ts.tensor_allocator(cta_group=1, cols=512)
            arena.provision(tmem_slot.smem_u32)
            if thread == 0:
                tmem_ready.arrive()
        nblk = ts.uniform.load("u32", ts.ops.mad_wide(0, 4, meta), readonly=False)
        tasks = nblk * NTILES
        if warp < pfb_CONV:
            tmem_ready.wait()
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            accs = ts.tensor_allocator(base, cta_group=1, cols=512).stages(
                2, pf_ACC_TILE
            )
            task = cta
            count = ts.uniform.wrap(0)
            it = ts.uniform.wrap(0)
            wq_l = warp & 3  # k16 tile within the 64-wide stage
            q4 = warp >> 2  # which quarter of the B tile (64 n rows)
            kk = wq_l * 16 + (lane & 3) * 2
            nl = lane >> 2
            ach = thread & 7
            arow = thread >> 3
            aoff = arow * 128 + ((ach ^ (arow & 7)) << 4)
            # stmatrix x4 lane address: matrix qm = (dn, dk) quarter, row r8; the 4 words of a packed
            # weight word are exactly 4 mma.sync-layout 8x8 b16 matrices of the K-major swizzled B tile
            r8 = lane & 7
            qm = lane >> 3
            stm_off = (q4 * 64 + (qm >> 1) * 8 + r8) * 128 + (
                (((wq_l * 2) + (qm & 1)) ^ r8) << 4
            )
            if up:
                ntm_l = (q4 >> 1) * (pf_INT_ // 64) + (q4 & 1)
            else:
                ntm_l = q4

            def epilogue(pc, row0, rend, nt, epr, ewt):
                # warp -> (accumulator aa, column half hh, TMEM lane quarter)
                acc_ready.at(0, phase=pc & 1).wait()
                slane = (warp & 3) << 5
                for aa in range(2):
                    for hh in range(2):
                        if q4 == aa * 2 + hh:
                            acc = accs[aa]
                            row = row0 + aa * 128 + (thread & 127)
                            if up:
                                for c in range(2):
                                    fr = [
                                        ts.tmem.load(
                                            pf_FRAG,
                                            acc,
                                            col_offset=hh * 64 + c * 32,
                                            superlane=slane,
                                        ),
                                        ts.tmem.load(
                                            pf_FRAG,
                                            acc,
                                            col_offset=128 + hh * 64 + c * 32,
                                            superlane=slane,
                                        ),
                                    ]
                                    ts.tmem.wait_load()
                                    v = []
                                    for f in fr:
                                        v.extend(f.regs)
                                    v = pf__rbf_all(v)
                                    res = []
                                    for jj in range(32):
                                        gq = ts.minimum(v[jj], 10.0)
                                        uq = ts.maximum(
                                            ts.minimum(v[32 + jj], 10.0), -10.0
                                        )
                                        res.append(
                                            ts.silu(gq, implementation=pfb_SILU) * uq
                                        )
                                    hw = tuple(
                                        ts.ops.pack(
                                            (res[2 * i], res[2 * i + 1]), dtype="bf16"
                                        )
                                        for i in range(16)
                                    )
                                    if row < rend:
                                        address = ts.ops.mad_wide(
                                            row * (pf_INT_ // 8) + nt * 16, 16, out
                                        )
                                        for cc in range(4):
                                            ts.gmem.store(
                                                address,
                                                hw[4 * cc : 4 * cc + 4],
                                                dtype="u32",
                                                width=4,
                                                byte_offset=128 * hh + 64 * c + 16 * cc,
                                            )
                            else:
                                pr = epr
                                wt = ewt
                                address = ts.ops.mad_wide(
                                    pr * (pf_HID // 8) + nt * 32, 16, out
                                )
                                for c2 in range(2):
                                    frs = [
                                        ts.tmem.load(
                                            pf_FRAG,
                                            acc,
                                            col_offset=hh * 128 + (2 * c2 + i2) * 32,
                                            superlane=slane,
                                        )
                                        for i2 in range(2)
                                    ]
                                    ts.tmem.wait_load()
                                    for i2 in range(2):
                                        c = 2 * c2 + i2
                                        v = list(frs[i2].regs)
                                        hw = tuple(
                                            ts.ops.pack(
                                                (v[2 * i] * wt, v[2 * i + 1] * wt),
                                                dtype="bf16",
                                            )
                                            for i in range(16)
                                        )
                                        if row < rend:
                                            for cc in range(2):
                                                ts.gmem.store(
                                                    address,
                                                    hw[8 * cc : 8 * cc + 8],
                                                    dtype="u32",
                                                    width=8,
                                                    byte_offset=256 * hh
                                                    + 64 * c
                                                    + 32 * cc,
                                                )
                ts.sync.fence_before_thread_sync()
                acc_empty.at(0).arrive()

            prow0 = thread - thread
            prend = thread - thread
            pnt = thread - thread
            ppr = thread - thread
            pwt = ts.ops.bitcast(thread - thread, "f32")
            while task < tasks:
                blk = task // NTILES
                nt = task - blk * NTILES
                binfo = ts.gmem.load(
                    "u32", ts.ops.mad_wide(blk_off + blk * 4, 4, meta), width=4
                )
                e = binfo[0]
                row0 = binfo[1]
                rend = binfo[2]
                two = rend > row0 + 128
                if up:
                    cpr = ppr
                    cwt = pwt
                else:
                    ecrow = ts.minimum(
                        row0 + (q4 >> 1) * 128 + (thread & 127), rend - 1, dtype="u32"
                    )
                    cpr = ts.gmem.load("u32", ts.ops.mad_wide(rp_off + ecrow, 4, meta))
                    cwt = ts.gmem.load("f32", ts.ops.mad_wide(cpr, 4, tw))
                arows = []
                for p in range(4):
                    crp = ts.minimum(row0 + p * 64 + arow, rend - 1, dtype="u32")
                    if up:
                        prp = ts.gmem.load(
                            "u32", ts.ops.mad_wide(rp_off + crp, 4, meta)
                        )
                        arows.append(ts.ops.mad_wide(prp >> 3, pf_HID * 2, a_src))
                    else:
                        arows.append(ts.ops.mad_wide(crp, pf_INT_ * 2, a_src))
                ntm = (ntm_l + nt * 2) if up else (ntm_l + nt * 4)
                for ks in ts.uniform.range(KSTEPS, kind="dynamic", unroll=1):
                    sr, stage = ts.uniform.divmod_const(it, pfb_STAGES)

                    def issue_a(st, kv):
                        a0 = inputs[st].A0.smem_u32 + aoff
                        a1 = inputs[st].A1.smem_u32 + aoff
                        for p in range(2):
                            ts.cp_async.load(
                                a0 + p * 8192,
                                ts.ops.mad_wide(kv * 8 + ach, 16, arows[p]),
                                bytes_=16,
                            )
                        if two:
                            for p in range(2):
                                ts.cp_async.load(
                                    a1 + p * 8192,
                                    ts.ops.mad_wide(kv * 8 + ach, 16, arows[2 + p]),
                                    bytes_=16,
                                )

                    if ks == 0:
                        if it >= pfb_STAGES:
                            done.at(stage, phase=(sr & 1) ^ 1).wait()
                        issue_a(stage, ks)
                        ts.cp_async.commit_group()
                    nit = it + 1
                    nsr, nstage = ts.uniform.divmod_const(nit, pfb_STAGES)
                    if ks + 1 < KSTEPS:
                        if nit >= pfb_STAGES:
                            done.at(nstage, phase=(nsr & 1) ^ 1).wait()
                        issue_a(nstage, ks + 1)
                    ts.cp_async.commit_group()
                    wfull.at(stage, phase=sr & 1).wait()
                    wbs = wring.smem_u32 + stage * pfb_WSTAGE_B
                    wcur = ts.shared.load(
                        "u32", wbs + (wq_l * 4 + q4) * 512 + lane * 16, width=4
                    )
                    scur = ts.shared.load(
                        "u32", wbs + 16 * 512 + q4 * 128 + nl * 16, width=4
                    )
                    bst = inputs[stage].B.smem_u32 + stm_off
                    for w in range(4):
                        word = wcur[w]
                        sw2 = scur[w]
                        s_n = ts.ops.byte_permute(sw2, sw2, 0x1010)
                        s_n8 = ts.ops.byte_permute(sw2, sw2, 0x3232)
                        vals = []
                        for q, dn, dk in ((0, 0, 0), (1, 0, 8), (2, 8, 0), (3, 8, 8)):
                            tq = ((word >> (4 * q)) & 0x000F000F) | 0x43004300
                            d = ts.fma(
                                ts.ops.bitcast(tq, "bf16x2"),
                                ts.ops.bitcast(tq * 0 + 0x3F803F80, "bf16x2"),
                                ts.ops.bitcast(tq * 0 + 0xC308C308, "bf16x2"),
                            )
                            vq = ts.fma(
                                d,
                                ts.ops.bitcast(s_n if dn == 0 else s_n8, "bf16x2"),
                                ts.ops.bitcast(tq * 0 + 0x80008000, "bf16x2"),
                            )
                            vals.append(vq)
                        ts.shared.store_matrix(bst + w * 2048, vals, count=4)
                    ts.cp_async.wait_group(1)
                    ts.sync.fence_async_shared()
                    wempty.at(stage).arrive()
                    full.at(stage).arrive()
                    it = ts.uniform.wrap(it + 1)
                    if ks == pfb_EPI_KS:
                        if count >= 1:
                            epilogue(count - 1, prow0, prend, pnt, ppr, pwt)
                prow0 = row0
                prend = rend
                pnt = thread - thread + nt
                ppr = cpr
                pwt = cwt
                task = ts.uniform.wrap(task + pfb_GRID)
                count = ts.uniform.wrap(count + 1)
            if count >= 1:
                epilogue(count - 1, prow0, prend, pnt, ppr, pwt)
        elif warp == pfb_CONV:
            tmem_ready.wait()
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            accs = ts.tensor_allocator(base, cta_group=1, cols=512).stages(
                2, pf_ACC_TILE
            )
            acc0 = accs[0]
            acc1 = accs[1]
            task = cta
            count = ts.uniform.wrap(0)
            it = ts.uniform.wrap(0)
            while task < tasks:
                blk = task // NTILES
                binfo = ts.gmem.load(
                    "u32", ts.ops.mad_wide(blk_off + blk * 4, 4, meta), width=4
                )
                two = binfo[2] > binfo[1] + 128
                if count >= 1:
                    acc_empty.at(0, phase=(count & 1) ^ 1).wait()
                for ks in ts.uniform.range(KSTEPS, kind="dynamic", unroll=1):
                    sr, stage = ts.uniform.divmod_const(it, pfb_STAGES)
                    full.at(stage, phase=sr & 1).wait()
                    if ts.arch.elect_leader():
                        ts.group(4).mma_ABt(
                            acc0,
                            inputs[stage].A0,
                            inputs[stage].B,
                            pf_MMA,
                            a_desc=inputs[stage].A0.matrix_descriptor(mn_major=False),
                            b_desc=inputs[stage].B.matrix_descriptor(mn_major=False),
                            accumulate=ks != 0,
                            dst_cta_mask=None,
                        )
                        if two:
                            ts.group(4).mma_ABt(
                                acc1,
                                inputs[stage].A1,
                                inputs[stage].B,
                                pf_MMA,
                                a_desc=inputs[stage].A1.matrix_descriptor(
                                    mn_major=False
                                ),
                                b_desc=inputs[stage].B.matrix_descriptor(
                                    mn_major=False
                                ),
                                accumulate=ks != 0,
                                dst_cta_mask=None,
                            )
                        ts.mma_commit(pf_MMA, done.at(stage), dst_cta_mask=None)
                    it = ts.uniform.wrap(it + 1)
                if ts.arch.elect_leader():
                    ts.mma_commit(pf_MMA, acc_ready.at(0), dst_cta_mask=None)
                task = ts.uniform.wrap(task + pfb_GRID)
                count = ts.uniform.wrap(count + 1)
        elif warp == pfb_CONV + 1:
            # weight producer: one k-step's packed weights and group scales per ring stage, by bulk copies
            task = cta
            it = ts.uniform.wrap(0)
            while task < tasks:
                blk = task // NTILES
                nt = task - blk * NTILES
                e = ts.gmem.load("u32", ts.ops.mad_wide(blk_off + blk * 4, 4, meta))
                for ks in ts.uniform.range(KSTEPS, kind="dynamic", unroll=1):
                    sr, stage = ts.uniform.divmod_const(it, pfb_STAGES)
                    if it >= pfb_STAGES:
                        wempty.at(stage, phase=(sr & 1) ^ 1).wait()
                    if ts.arch.elect_leader():
                        ready = wfull.at(stage)
                        ready.expect_tx(pfb_WSTAGE_B)
                        dst = wring.smem_u32 + stage * pfb_WSTAGE_B
                        g = (ks * pf_KB) // 128
                        for pr in range(2):
                            ntm0 = (
                                (pr * (pf_INT_ // 64) + nt * 2)
                                if up
                                else (nt * 4 + pr * 2)
                            )
                            for kl in range(4):
                                src = ts.ops.mad_wide(
                                    ((e * KT + ks * 4 + kl) * NT64 + ntm0) * 512, 1, wq
                                )
                                ts.tma.load_async_bytes(
                                    dst + (kl * 4 + pr * 2) * 512, src, 1024, ready
                                )
                            ssrc = ts.ops.mad_wide(
                                ((e * G + g) * NT64 + ntm0) * 8, 16, sc
                            )
                            ts.tma.load_async_bytes(
                                dst + 16 * 512 + pr * 256, ssrc, 256, ready
                            )
                    it = ts.uniform.wrap(it + 1)
                task = ts.uniform.wrap(task + pfb_GRID)
        ts.sync.sync_threads()
        if warp == 0:
            base = ts.shared.load("u32", tmem_slot.smem_u32)
            ts.tensor_allocator(base, cta_group=1, cols=512).deprovision()

    @ts.jit
    def launch(out, a_src, wq, sc, meta, tw, blk_off, rp_off, stream):
        kernel(out, a_src, wq, sc, meta, tw, blk_off, rp_off).launch(
            grid=pfb_GRID,
            block=pfb_THREADS,
            shared_memory=pfb_SHARED_BYTES,
            stream=stream,
        )

    return launch


def pf__reduce_kernel():
    @ts.kernel(reqntid=(256, 1, 1))
    def kernel(out, pairs, ids, m):
        i = ts.arch.block_idx_x() * 256 + ts.arch.thread_idx_x()
        total = m * (pf_HID // 8)
        while i < total:
            t = i // (pf_HID // 8)
            c = i - t * (pf_HID // 8)
            acc = [ts.ops.constant(0.0, dtype="f32") for _ in range(8)]
            for j in range(pf_TOPK_):
                e = ts.gmem.load("u32", ts.ops.mad_wide(t * pf_TOPK_ + j, 4, ids))
                wv = ts.gmem.load(
                    "u32",
                    ts.ops.mad_wide((t * pf_TOPK_ + j) * (pf_HID // 8) + c, 16, pairs),
                    width=4,
                )
                for q in range(4):
                    lo = ts.ops.bitcast(wv[q] << 16, "f32")
                    hi = ts.ops.bitcast(wv[q] & 0xFFFF0000, "f32")
                    acc[2 * q] = acc[2 * q] + ts.ops.select(e < pf_E_, lo, 0.0)
                    acc[2 * q + 1] = acc[2 * q + 1] + ts.ops.select(e < pf_E_, hi, 0.0)
            words = tuple(
                ts.ops.pack((acc[2 * q], acc[2 * q + 1]), dtype="bf16")
                for q in range(4)
            )
            ts.gmem.store(ts.ops.mad_wide(i, 16, out), words, dtype="u32", width=4)
            i = i + pf_RGRID * 256

    @ts.jit
    def launch(out, pairs, ids, m, stream):
        kernel(out, pairs, ids, m).launch(grid=pf_RGRID, block=256, stream=stream)

    return launch


pf__PROGS = {}


def pf__prog(name, builder, *example):
    p = pf__PROGS.get(name)
    if p is None:
        p = ts.compile(builder(), *example)
        pf__PROGS[name] = p
    return p


def pf_moe_route(
    meta: torch.Tensor,
    topk_ids: torch.Tensor,
    m8: int,
    blk_off: int,
    pos_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "route", pf__route_kernel, meta, topk_ids, m8, blk_off, pos_off, rp_off, s
    )(meta, topk_ids, m8, blk_off, pos_off, rp_off, s)


def pf_moe_gemm1(
    inter: torch.Tensor,
    x: torch.Tensor,
    wq: torch.Tensor,
    sc: torch.Tensor,
    meta: torch.Tensor,
    tw: torch.Tensor,
    blk_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "g1",
        lambda: pf__gemm("gate_up"),
        inter,
        x,
        wq,
        sc,
        meta,
        tw,
        blk_off,
        rp_off,
        s,
    )(inter, x, wq, sc, meta, tw, blk_off, rp_off, s)


def pf_moe_gemm2(
    pairs: torch.Tensor,
    inter: torch.Tensor,
    wq: torch.Tensor,
    sc: torch.Tensor,
    meta: torch.Tensor,
    tw: torch.Tensor,
    blk_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "g2",
        lambda: pf__gemm("down"),
        pairs,
        inter,
        wq,
        sc,
        meta,
        tw,
        blk_off,
        rp_off,
        s,
    )(pairs, inter, wq, sc, meta, tw, blk_off, rp_off, s)


def pf_moe_reduce(
    out: torch.Tensor, pairs: torch.Tensor, topk_ids: torch.Tensor, m: int
) -> None:
    s = torch.cuda.current_stream()
    pf__prog("reduce", pf__reduce_kernel, out, pairs, topk_ids, m, s)(
        out, pairs, topk_ids, m, s
    )


def pfb_moe_route(
    meta: torch.Tensor,
    topk_ids: torch.Tensor,
    m8: int,
    blk_off: int,
    pos_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "route256",
        lambda: pf__route_kernel(8),
        meta,
        topk_ids,
        m8,
        blk_off,
        pos_off,
        rp_off,
        s,
    )(meta, topk_ids, m8, blk_off, pos_off, rp_off, s)


def pfb_moe_gemm1(
    inter: torch.Tensor,
    x: torch.Tensor,
    wq: torch.Tensor,
    sc: torch.Tensor,
    meta: torch.Tensor,
    tw: torch.Tensor,
    blk_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "g1b",
        lambda: pfb__gemm("gate_up"),
        inter,
        x,
        wq,
        sc,
        meta,
        tw,
        blk_off,
        rp_off,
        s,
    )(inter, x, wq, sc, meta, tw, blk_off, rp_off, s)


def pfb_moe_gemm2(
    pairs: torch.Tensor,
    inter: torch.Tensor,
    wq: torch.Tensor,
    sc: torch.Tensor,
    meta: torch.Tensor,
    tw: torch.Tensor,
    blk_off: int,
    rp_off: int,
) -> None:
    s = torch.cuda.current_stream()
    pf__prog(
        "g2b",
        lambda: pfb__gemm("down"),
        pairs,
        inter,
        wq,
        sc,
        meta,
        tw,
        blk_off,
        rp_off,
        s,
    )(pairs, inter, wq, sc, meta, tw, blk_off, rp_off, s)


_PF_KERNELS = {
    "pf_moe_route": ("meta",),
    "pf_moe_gemm1": ("inter",),
    "pf_moe_gemm2": ("pairs",),
    "pf_moe_reduce": ("out",),
}

pf_PREFILL_MIN_M = 512
pfb_MIN_M = 6144


def pf__tessella_moe(
    output,
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    workspace13,
    workspace2,
):
    m = hidden_states.size(0)
    m8 = m * pf_TOPK_
    maxb = m8 // 128 + pf_E_ + 1
    blk_off = 16
    pos_off = blk_off + 4 * maxb
    rp_off = pos_off + m8
    meta = output.view(-1).view(
        torch.int32
    )  # scratch until the final reduce writes output
    inter = workspace13.view(-1)[: m8 * pf_INT_]
    pairs = workspace2.view(-1)[: m8 * pf_HID]
    ids = topk_ids.view(-1)
    tw = topk_weights.view(-1)
    if m >= pfb_MIN_M:
        pfb_moe_route(meta, ids, m8, blk_off, pos_off, rp_off)
        pfb_moe_gemm1(inter, hidden_states, w1, w1_scale, meta, tw, blk_off, rp_off)
        pfb_moe_gemm2(pairs, inter, w2, w2_scale, meta, tw, blk_off, rp_off)
    else:
        pf_moe_route(meta, ids, m8, blk_off, pos_off, rp_off)
        pf_moe_gemm1(inter, hidden_states, w1, w1_scale, meta, tw, blk_off, rp_off)
        pf_moe_gemm2(pairs, inter, w2, w2_scale, meta, tw, blk_off, rp_off)
    pf_moe_reduce(output, pairs, ids, m)


KERNELS = {
    "moe_route": ("cnt", "act", "nact", "rows", "xh", "ctl"),
    "moe_fused": ("h", "y", "ctl"),
    "moe_gemm1": ("out",),
    "moe_gemm2": ("out",),
    "moe_reduce": ("out",),
    "pf_moe_route": ("meta",),
    "pf_moe_gemm1": ("inter",),
    "pf_moe_gemm2": ("pairs",),
    "pf_moe_reduce": ("out",),
    "pfb_moe_route": ("meta",),
    "pfb_moe_gemm1": ("inter",),
    "pfb_moe_gemm2": ("pairs",),
}


def _decode(
    self, output, hidden_states, w1, w2, topk_weights, topk_ids, workspace13, workspace2
):
    m = hidden_states.size(0)
    ws = workspace13.view(-1)
    h = ws[: m * TOPK * INTER].view(m * TOPK, INTER)
    meta = ws[m * TOPK * INTER :].view(torch.int32)
    cnt = meta[:E]
    nact = meta[E : E + 1]
    act = meta[E + 8 : E + 8 + 512]
    rows = meta[E + 8 + 512 : E + 8 + 512 + E * m]
    xh = ws[m * TOPK * INTER + 2 * (E + 8 + 512 + E * m) + 64 :][: m * HIDDEN].view(
        m, HIDDEN
    )
    xo = m * TOPK * INTER + 2 * (E + 8 + 512 + E * m) + 64
    ctl = ws[xo + m * HIDDEN :][: 2 * CTL].view(torch.int32)
    y = workspace2.view(-1)[: m * TOPK * HIDDEN].view(m * TOPK, HIDDEN)
    moe_route(topk_ids, cnt, act, nact, rows, hidden_states, xh, ctl, m)
    if m >= FUSED_MIN_M:
        moe_fused(
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            xh,
            h,
            cnt,
            act,
            nact,
            rows,
            topk_weights,
            y,
            ctl,
            m,
        )
    else:
        moe_gemm1(w1, self.w1_scale, xh, cnt, act, nact, rows, topk_weights, h, m)
        moe_gemm2(w2, self.w2_scale, h, cnt, act, nact, rows, topk_weights, y, m)
    moe_reduce(topk_ids, y, output, m)


def apply(
    self,
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    a1q_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    expert_tokens_meta: mk.ExpertTokensMetadata | None,
    apply_router_weight_on_input: bool,
):
    assert self.w1_scale is not None
    assert self.w2_scale is not None

    if (
        hidden_states.size(0) >= pf_PREFILL_MIN_M
        and self._lora_context is None
        and not apply_router_weight_on_input
        and not self._uses_post_gemm2_hook(hidden_states.size(0))
    ):
        pf__tessella_moe(
            output,
            hidden_states,
            w1,
            w2,
            self.w1_scale,
            self.w2_scale,
            topk_weights,
            topk_ids,
            workspace13,
            workspace2,
        )
        return

    if (
        4 <= hidden_states.size(0) <= DECODE_MAX
        and self._lora_context is None
        and not self._uses_post_gemm2_hook(hidden_states.size(0))
    ):
        _decode(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            workspace13,
            workspace2,
        )
        return

    hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])
    ctx = self._lora_context
    if hooked and (apply_router_weight_on_input or ctx is not None):
        raise NotImplementedError(
            "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
            "router weights on the input nor LoRA."
        )
    if ctx is None:

        def finalize_expert_output(input, output, topk_ids, expert_map):
            if hooked:
                self._run_post_gemm2_hook(
                    route_major_moe_output(input, topk_weights, topk_ids, expert_map),
                    output,
                )
                return
            self.moe_sum(input, output, topk_ids, expert_map)

        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=finalize_expert_output,
            expert_map=expert_map,
            output=output,
            # Workspaces are swapped in workspace_shapes() to account for proper
            # output buffer allocation. Please refer to workspace_shapes().
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=not hooked,
        )
        return

    # LoRA path: wrap activation_func and moe_sum to inject LoRA at the
    # two natural injection points.
    #
    # Marlin uses moe_align_block_size (same as TritonExperts) so
    # intermediate_cache1 is indexed by flat (token, expert) pair index,
    # which is compatible with add_lora_fused_moe's scatter mechanism.

    M = hidden_states.size(0)
    top_k_num = topk_ids.size(1)
    lora_state: dict = {}

    def activation_with_lora(
        act_enum: MoEActivation,
        act_output: torch.Tensor,
        act_input: torch.Tensor,
        *,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        # act_input  = intermediate_cache1 (M*topk, 2N for gated)
        # act_output = intermediate_cache2 (M*topk, N)

        (
            sorted_token_ids_lora,
            expert_ids_lora,
            num_tokens_post_padded_lora,
            token_lora_mapping,
        ) = self.apply_w13_lora(
            ctx,
            y=act_input,
            x=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_map=expert_map,
            w1=w1,
            w2=w2,
            num_tokens=M,
            top_k_num=top_k_num,
        )
        lora_state.update(
            {
                "sorted": sorted_token_ids_lora,
                "eids": expert_ids_lora,
                "npad": num_tokens_post_padded_lora,
                "tlm": token_lora_mapping,
            }
        )
        self.activation(
            act_enum,
            act_output,
            act_input,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
        lora_state["cache2"] = act_output

    def moe_sum_with_lora(
        moe_out: torch.Tensor,
        out: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        # moe_out shape: (M, topk, K)
        self.apply_w2_lora(
            ctx,
            y=moe_out,
            x=lora_state["cache2"],
            topk_weights=topk_weights,
            sorted_token_ids_lora=lora_state["sorted"],
            expert_ids_lora=lora_state["eids"],
            num_tokens_post_padded_lora=lora_state["npad"],
            token_lora_mapping=lora_state["tlm"],
            num_tokens=M,
            w1=w1,
            w2=w2,
            top_k_num=top_k_num,
        )
        self.moe_sum(moe_out, out, topk_ids, expert_map)

    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=self.w1_bias,
        bias2=self.w2_bias,
        w1_scale=self.w1_scale,
        w2_scale=self.w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_scale1=self.g1_alphas,
        global_scale2=self.g2_alphas,
        w1_zeros=self.w1_zp,
        w2_zeros=self.w2_zp,
        quant_type_id=self.quant_type_id,
        apply_router_weight_on_input=apply_router_weight_on_input,
        global_num_experts=global_num_experts,
        activation=activation,
        activation_func=activation_with_lora,
        activation_config=self.activation_config,
        moe_sum=moe_sum_with_lora,
        expert_map=expert_map,
        output=output,
        intermediate_cache13=workspace2,
        intermediate_cache2=workspace13,
    )
