"""Tessella port of v3 HummingIndexedExperts.apply, decode path up to 192 tokens.

Decode (m <= 128, which covers DSpark verify steps of 32 sequences x 4 tokens): routing prep (per-expert pick
lists, a list of active (expert, 4-token pass) work units) -> INT3 gate/up grouped GEMV -> clamped SwiGLU -> INT3
down grouped GEMV (top-k weight applied) -> bf16.  The GEMVs are stream-K: every CTA takes one contiguous, equal range
of 128-K stages over (pass, N tile, K group), so the grid ends together whatever the routing.  m > 128 calls #54's
apply unchanged.
"""

import torch
from tessella import nvidia as ts

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import *  # noqa: F401,F403
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe_tkdsl as _v2
from vllm.model_executor.layers.fused_moe.experts import fused_humming_moe_tkdsl_v3 as _v3
from vllm.model_executor.layers.fused_moe.experts import int3_moe_paths

K1, N1 = 5120, 4608
I2 = 2304
K2, N2 = 2304, 5120
TOPK = 6
DECODE_MAX = 192
CAP = DECODE_MAX  # max picks per expert: ids are distinct per token, so at most m <= DECODE_MAX
NEW_MIN = 9    # m >= NEW_MIN runs the Tessella decode path; below, v3 apply

WPR1 = N1 * 3 // 2               # u32 words per 16-K row of w13
W1E = (K1 // 16) * WPR1          # words per expert of w13
WPR2 = N2 * 3 // 2
W2E = (K2 // 16) * WPR2

STAGES = 2
NCW = 8                          # consumer warps
THREADS = (NCW + 1) * 32
SEG = 768                        # u32 words per 16-K row of a stage (8 chunks x 96)
RPS = 8                          # 16-K weight rows per pipeline stage (one 128-K group)
SPG = 8 // RPS                   # pipeline stages per 128-K group
REC = 68                         # u32 words per (token, 128-K group) record
XROW = 80                        # padded words per token row in the x stage
REC2 = 2 * XROW
TPP = 4                          # tokens per pass (two B columns per token)
PB_LO = 2
PB_HI = 4
PB_SPLIT = 128
# PB = 4                           # passes per work block: one weight decode feeds PB passes' MMAs   (per variant: see _build)
# TPB = TPP * PB   (per variant: see _build)
CORR_A = -(1024.0 / 2 - 16 * 128.0 + 4)
CORR_B = -(128.0 + 4)
PSTR = 8 * XROW + 16             # words per pass in the x stage (padded: the merged loads of passes 0/1 hit other banks)
# STAGE_X = PB * PSTR   (per variant: see _build)
MERGE = 1                        # 2-pass blocks: one f16 T MMA serves both passes (B columns 2t / 2t+1 = pass 0 / 1)
STAGE_W = RPS * SEG
G1 = K1 // 128
G2 = K2 // 128
T1 = I2 // 256                   # gate/up tiles per expert
T2 = N2 // 512                   # down tiles per expert
SSTAGE = 256                     # u32 words of bf16 group scales per stage (512 scale columns)
# SMEM = STAGES * (STAGE_W + STAGE_X + SSTAGE) * 4 + 256   (per variant: see _build)

PREP_THREADS = 512
CPS = 2                          # persistent CTAs per SM
MAXREG = 96
ZCTAS = 128                      # prep CTAs zeroing gu/osum and writing x records (on the critical path before gemm_gu)
SPLIT1 = 8
SPLIT2 = 6
KS = 1
TMAP = 1
L2P = None
PDL = 1
SMAP = 1
_WCACHE = ts.tma.CachePolicy.EVICT_FIRST
ORDER = 0                        # expert-major (tile, pass) item order: passes of one weight tile run together


def _cst(v):
    return ts.ops.constant(v, dtype="u32")


@ts.inline
def _write_rec(dst, rec, lane, p0, p1):
    """Lane holds k = 4*lane..4*lane+3 of one 128-K group as two bf16x2 words; writes the f16/bf16 record pair of
    the paired-code decode (type 0 at 0, type 1 at +XROW) and the f32 zero-point correction at word 0."""
    r = lane >> 2
    c4 = lane & 3
    isb = c4 >> 1
    a0, a1 = ts.ops.unpack(ts.ops.bitcast(p0, "bf16x2"))
    a2, a3 = ts.ops.unpack(ts.ops.bitcast(p1, "bf16x2"))
    s = (a0 + a1) + (a2 + a3)
    coef = ts.ops.select(isb > 0, CORR_B, CORR_A)
    tot = ts.warp.sum(s * coef)
    base = rec * REC2 + 4 + (r >> 1) * 16 + (c4 & 1) * 8 + (r & 1)
    if isb > 0:
        ts.gmem.store(ts.ops.mad_wide(base + 2, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a0, a1), dtype="bf16"), "u32"), dtype="u32")
        ts.gmem.store(ts.ops.mad_wide(base + 6, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a2, a3), dtype="bf16"), "u32"), dtype="u32")
    else:
        ts.gmem.store(ts.ops.mad_wide(base, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a0 * 0.5, a1 * 0.5), dtype="f16"), "u32"), dtype="u32")
        ts.gmem.store(ts.ops.mad_wide(base + 4, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a2 * 0.5, a3 * 0.5), dtype="f16"), "u32"), dtype="u32")
        zw = lane - lane
        ts.gmem.store(ts.ops.mad_wide(base + XROW, 4, dst), zw, dtype="u32")
        ts.gmem.store(ts.ops.mad_wide(base + XROW + 4, 4, dst), zw, dtype="u32")
        ts.gmem.store(ts.ops.mad_wide(base + XROW + 2, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a0 * -16.0, a1 * -16.0), dtype="bf16"), "u32"), dtype="u32")
        ts.gmem.store(ts.ops.mad_wide(base + XROW + 6, 4, dst),
                      ts.ops.bitcast(ts.ops.pack((a2 * -16.0, a3 * -16.0), dtype="bf16"), "u32"), dtype="u32")
    if lane == 0:
        ts.gmem.store(ts.ops.mad_wide(rec * REC2, 4, dst), tot, dtype="f32")


def _build(PB):
    """All kernels whose layout depends on PB (passes per work block); compiled once per variant."""
    TPB = TPP * PB
    STAGE_X = PB * PSTR
    SMEM = STAGES * (STAGE_W + STAGE_X + SSTAGE) * 4 + 256

    @ts.kernel(maxntid=(PREP_THREADS, 1, 1))
    def _v3_prep_k(ids, cnt, rows, act, nact, gu, osum, x, xp, m, nexp):
        """CTA 0 routes: per-expert pick lists and the list of work passes (expert | pass << 16, one per 4 picks of an
        active expert).  The other CTAs zero the f32 accumulators and write x as permuted records."""
        tid = ts.arch.thread_idx_x()
        bid = ts.arch.block_idx_x()
        if PDL:
            ts.pdl.arrive()
        if bid > 0:
            zero = ts.ops.constant(0.0, dtype="f32")
            z4 = (zero, zero, zero, zero)
            n1 = m * (TOPK * N1 // 4)
            stride = (ZCTAS) * PREP_THREADS
            for i in ts.range((n1 + stride - 1) // stride):
                idx = (bid - 1) * PREP_THREADS + tid + i * stride
                if idx < n1:
                    ts.gmem.store(ts.ops.mad_wide(idx, 16, gu), z4, dtype="f32", width=4)
            n2 = m * (N2 // 4)
            for i in ts.range((n2 + stride - 1) // stride):
                idx = (bid - 1) * PREP_THREADS + tid + i * stride
                if idx < n2:
                    ts.gmem.store(ts.ops.mad_wide(idx, 16, osum), z4, dtype="f32", width=4)
            nrec = m * G1
            wstride = ZCTAS * (PREP_THREADS // 32)
            wg = (bid - 1) * (PREP_THREADS // 32) + (tid >> 5)
            for i in ts.range((nrec + wstride - 1) // wstride):
                rec = wg + i * wstride
                if rec < nrec:
                    t = rec // G1
                    g = rec - t * G1
                    xv = ts.gmem.load("u32", ts.ops.mad_wide(t * K1 + g * 128 + (tid & 31) * 4, 2, x), width=2)
                    _write_rec(xp, rec, tid & 31, xv[0], xv[1])
            return
        alloc = ts.shared_allocator()
        cs = alloc.allocate(ts.sv("u32", PREP_THREADS))
        ws = alloc.allocate(ts.sv("u32", 16))
        lane = tid & 31
        warp = tid >> 5
        ts.shared.store(cs.element_addr(tid), tid - tid, dtype="u32")
        ts.sync.sync_threads()
        n = m * TOPK
        for b in ts.range((n + PREP_THREADS - 1) // PREP_THREADS):
            i = b * PREP_THREADS + tid
            if i < n:
                e = ts.gmem.load("u32", ts.ops.mad_wide(i, 4, ids))
                if e < nexp:
                    pos = ts.shared.atomic(cs.element_addr(e), 1, dtype="u32", op="add")
                    ts.gmem.store(ts.ops.mad_wide(e * CAP + pos, 4, rows), i, dtype="u32")
        ts.sync.sync_threads()
        c = ts.shared.load("u32", cs.element_addr(tid))
        valid = tid < nexp
        if valid:
            ts.gmem.store(ts.ops.mad_wide(tid, 4, cnt), c, dtype="u32")
        npass = (c + (TPB - 1)) // TPB
        incl = ts.warp.scan(npass, lane=lane)
        if lane == 31:
            ts.shared.store(ws.element_addr(warp), incl, dtype="u32")
        ts.sync.sync_threads()
        pre = tid - tid
        tot = tid - tid
        for w in range(PREP_THREADS // 32):
            v = ts.shared.load("u32", ws.element_addr(w))
            pre = pre + ts.ops.select(w < warp, v, 0)
            tot = tot + v
        pos = pre + incl - npass
        for j in range(CAP // TPB):
            if j < npass:
                ts.gmem.store(ts.ops.mad_wide(pos + j, 4, act), tid + j * 65536, dtype="u32")
        if tid == 0:
            ts.gmem.store(nact, tot, dtype="u32")
            ts.gmem.store(ts.ops.mad_wide(1, 4, nact), tid - tid, dtype="u32")
            ts.gmem.store(ts.ops.mad_wide(2, 4, nact), tid - tid, dtype="u32")


    @ts.inline
    def _decode_v(w0, w1, w2, kc):
        """3 packed words of one 16-K row -> the 4 per-slice words (slice q is decoded later by _slice)."""
        mag, h32, h992, m6, m2 = kc
        s1 = ts.ops.shift_left(w1, 1, dtype="u32")
        s2 = ts.ops.shift_left(w2, 1, dtype="u32")
        v0 = ts.ops.shift_left(w0, 1, dtype="u32")
        v1 = ts.ops.bit_or(ts.ops.bit_and(s1, m6), ts.ops.bit_and(w0, ts.ops.bit_not(m6)))
        v2 = ts.ops.bit_or(ts.ops.bit_and(s2, m2), ts.ops.bit_and(w1, ts.ops.bit_not(m2)))
        return (v0, v1, v2, w2)


    @ts.inline
    def _slice(v, kc):
        mag, h32, h992, m6, m2 = kc
        vs = ts.ops.shift_right(v, 8, dtype="u32")
        t0 = ts.ops.bit_or(ts.ops.bit_and(v, 0x00EE00EE), mag)
        t1 = ts.ops.bit_or(ts.ops.bit_and(vs, 0x00EE00EE), mag)
        r0 = ts.fma(ts.ops.bitcast(t0, "f16x2"), h32, h992)
        r1 = ts.fma(ts.ops.bitcast(t1, "f16x2"), h32, h992)
        return (t0, t1, ts.ops.bitcast(r0, "u32"), ts.ops.bitcast(r1, "u32"))


    @ts.inline
    def _decode16(w0, w1, w2, kc):
        """3 packed words of one 16-K row -> per 16-row slice q: (T, T', R, R') (as #54's _decode16)."""
        mag, h32, h992, m6, m2 = kc
        s1 = ts.ops.shift_left(w1, 1, dtype="u32")
        s2 = ts.ops.shift_left(w2, 1, dtype="u32")
        v0 = ts.ops.shift_left(w0, 1, dtype="u32")
        v1 = ts.ops.bit_or(ts.ops.bit_and(s1, m6), ts.ops.bit_and(w0, ts.ops.bit_not(m6)))
        v2 = ts.ops.bit_or(ts.ops.bit_and(s2, m2), ts.ops.bit_and(w1, ts.ops.bit_not(m2)))
        v3 = w2
        out = []
        for v in (v0, v1, v2, v3):
            vs = ts.ops.shift_right(v, 8, dtype="u32")
            t0 = ts.ops.bit_or(ts.ops.bit_and(v, 0x00EE00EE), mag)
            t1 = ts.ops.bit_or(ts.ops.bit_and(vs, 0x00EE00EE), mag)
            r0 = ts.fma(ts.ops.bitcast(t0, "f16x2"), h32, h992)
            r1 = ts.fma(ts.ops.bitcast(t1, "f16x2"), h32, h992)
            out.append((t0, t1, ts.ops.bitcast(r0, "u32"), ts.ops.bitcast(r1, "u32")))
        return out


    @ts.inline
    def _load_scales(s, si):
        sv = ts.gmem.load("u32", ts.ops.mad_wide(si, 2, s), width=4)
        sc = []
        for i in range(4):
            lo, hi = ts.ops.unpack(ts.ops.bitcast(sv[i], "bf16x2"))
            sc.append(lo)
            sc.append(hi)
        return sc


    @ts.inline
    def _consume(wsm, xsm, st, woff, lane, kc, h, acc, NPB):
        """One stage (RPS rows of 16 K of one 128-K group, sub-stage h) for this warp's 64-col chunk, as row pairs x 4
        slices x 2 MMAs (T in f16 with columns [x_a/2 | 0], R in bf16 with [x_b | -16 x_a]); the correction seeds
        column 2t at the group's first sub-stage."""
        wbase = wsm + (st * STAGE_W + woff + lane * 3) * 4
        if NPB <= 0:
            # merged pair of passes: B column n = (token n>>1, pass n&1); T [x_a/2], R [x_b], R [-16 x_a]
            NPR = 1 if NPB == 0 else -NPB
            nb = lane >> 2
            mrow = st * STAGE_X + (nb & 1) * PSTR + (nb >> 1) * 2 * XROW + (lane & 3) * 4 + 4
            xa = [xsm + (mrow + pr * 2 * PSTR) * 4 for pr in range(NPR)]
            xb = [xsm + (mrow + pr * 2 * PSTR + XROW + 2) * 4 for pr in range(NPR)]
            if h == 0:
                acc = []
                for pr in range(NPR):
                    c0 = ts.shared.load("f32", xsm + (st * STAGE_X + 2 * pr * PSTR + (lane & 3) * 2 * XROW) * 4)
                    c1 = ts.shared.load("f32", xsm + (st * STAGE_X + (2 * pr + 1) * PSTR + (lane & 3) * 2 * XROW) * 4)
                    acc.append([(c0, c1, c0, c1) for _ in range(4)])
            else:
                acc = [list(a) for a in acc]
            for rl in range(RPS // 2):
                rp = h * (RPS // 2) + rl
                avs = [ts.shared.load("u32", xa[pr] + rp * 64, width=4) for pr in range(NPR)]
                bvs2 = [ts.shared.load("u32", xb[pr] + rp * 64, width=2) for pr in range(NPR)]
                vv = []
                for rr in range(2):
                    wa = wbase + (2 * rl + rr) * SEG * 4
                    a0 = ts.shared.load("u32", wa)
                    a1 = ts.shared.load("u32", wa + 4)
                    a2 = ts.shared.load("u32", wa + 8)
                    vv.append(_decode_v(a0, a1, a2, kc))
                for q in range(4):
                    d0 = _slice(vv[0][q], kc)
                    d1 = _slice(vv[1][q], kc)
                    tf = (d0[0], d0[1], d1[0], d1[1])
                    rf = (d0[2], d0[3], d1[2], d1[3])
                    for pr in range(NPR):
                        av = avs[pr]
                        bv2 = bvs2[pr]
                        a = ts.warp.mma_m16n8k16(tf, (av[0], av[1]), acc[pr][q], dtype="f16")
                        a = ts.warp.mma_m16n8k16(rf, (av[2], av[3]), a, dtype="bf16")
                        acc[pr][q] = ts.warp.mma_m16n8k16(rf, (bv2[0], bv2[1]), a, dtype="bf16")
            return acc
        xbase = xsm + (st * STAGE_X + (lane >> 2) * XROW + (lane & 3) * 4 + 4) * 4
        if h == 0:
            zero = ts.ops.constant(0.0, dtype="f32")
            acc = []
            for jp in range(NPB):
                cbase = xsm + (st * STAGE_X + jp * PSTR + (lane & 3) * 2 * XROW) * 4
                ca = ts.shared.load("f32", cbase)
                acc.append([(ca, zero, ca, zero) for _ in range(4)])
        else:
            acc = [list(a) for a in acc]
        for rl in range(RPS // 2):
            rp = h * (RPS // 2) + rl
            bvs = [ts.shared.load("u32", xbase + (jp * PSTR + rp * 16) * 4, width=4) for jp in range(NPB)]
            vv = []
            for rr in range(2):
                wa = wbase + (2 * rl + rr) * SEG * 4
                a0 = ts.shared.load("u32", wa)
                a1 = ts.shared.load("u32", wa + 4)
                a2 = ts.shared.load("u32", wa + 8)
                vv.append(_decode_v(a0, a1, a2, kc))
            for q in range(4):
                d0 = _slice(vv[0][q], kc)
                d1 = _slice(vv[1][q], kc)
                tf = (d0[0], d0[1], d1[0], d1[1])
                rf = (d0[2], d0[3], d1[2], d1[3])
                for jp in range(NPB):
                    bv = bvs[jp]
                    acc[jp][q] = ts.warp.mma_m16n8k16(tf, (bv[0], bv[1]), acc[jp][q], dtype="f16")
                    acc[jp][q] = ts.warp.mma_m16n8k16(rf, (bv[2], bv[3]), acc[jp][q], dtype="bf16")
        return acc


    def _make_gemm(is_g1, NCTAS):
        """Persistent stream-K grouped GEMV: the unit sequence is (pass, N tile, 128-K group), group fastest; CTA b takes
        units [b*U/NCTAS, (b+1)*U/NCTAS) and flushes each (pass, tile) partial with f32 reductions."""
        G = G1 if is_g1 else G2
        NT = T1 if is_g1 else T2
        WPR = WPR1 if is_g1 else WPR2
        WE = W1E if is_g1 else W2E
        NS = N1 if is_g1 else N2
        SPLIT = SPLIT1 if is_g1 else SPLIT2
        CTRI = 1 if is_g1 else 2       # work counter index in nact

        @ts.kernel(reqntid=(THREADS, 1, 1), name="v3_gemm_gu" if is_g1 else "v3_gemm_dn", max_registers=MAXREG)
        def gemm(wmap, smap, w, s, x, cnt, rows, act, nact, tw, dst):
            alloc = ts.dynamic_shared_allocator(SMEM)
            wbuf = alloc.allocate(ts.sv("u32", STAGES * STAGE_W), alignment=128)
            xbuf = alloc.allocate(ts.sv("u32", STAGES * STAGE_X), alignment=128)
            sbuf = alloc.allocate(ts.sv("u32", STAGES * SSTAGE), alignment=128)
            kbuf = alloc.allocate(ts.sv("u32", 8), alignment=16)
            mbuf = alloc.allocate(ts.sv("u32", STAGES * 4), alignment=16)
            full = alloc.mbarrier_array(STAGES)
            empty = alloc.mbarrier_array(STAGES)
            tid = ts.arch.thread_idx_x()
            bid = ts.arch.block_idx_x()
            warp = tid >> 5
            lane = tid & 31
            if PDL:
                if is_g1:
                    ts.pdl.wait()     # routing, x records and zeroed accumulators of _v3_prep_k
                ts.pdl.arrive()       # gu: after its wait, so a launched swiglu implies prep complete
            npas = ts.gmem.load("u32", nact)
            if tid == 0:
                for st in range(STAGES):
                    full[st].init(1)
                    empty[st].init(NCW * 32)
                ts.mbarrier.init_fence()
                ts.shared.store(kbuf.element_addr(0), _cst(0x64006400), dtype="u32")
                ts.shared.store(kbuf.element_addr(1), _cst(0x04000400), dtype="u32")
                ts.shared.store(kbuf.element_addr(2), _cst(0x42E042E0), dtype="u32")
                ts.shared.store(kbuf.element_addr(4), _cst(0x66666666), dtype="u32")
                ts.shared.store(kbuf.element_addr(5), _cst(0x22222222), dtype="u32")
            ts.sync.sync_threads()
            # Dynamic chunks from a global counter (zeroed by prep): whole items first, then the last NCTAS*KS items
            # split into SPLIT chunks each, so CTAs that share an SM and run at different speeds end together.
            nitem = npas * NT
            nsm = NCTAS * KS
            nb = ts.ops.select(nitem > nsm, nitem - nsm, 0)
            nch = nb + (nitem - nb) * SPLIT
            wsm = wbuf.smem_u32
            xsm = xbuf.smem_u32
            ssm = sbuf.smem_u32
            msm = mbuf.smem_u32
            if warp == NCW:
                if lane == 0:
                    seq = bid - bid
                    active = seq + 1
                    while active != 0:
                        c = ts.gmem.atomic(ts.ops.mad_wide(CTRI, 4, nact), 1, dtype="u32", op="add", order="relaxed",
                                           scope="gpu")
                        valid = c < nch
                        big = c < nb
                        j = c - nb
                        jq = j // SPLIT
                        part = j - jq * SPLIT
                        item = ts.ops.select(big, c, nb + jq)
                        g0 = ts.ops.select(big, 0, (part * G) // SPLIT)
                        g1 = ts.ops.select(big, G, ((part + 1) * G) // SPLIT)
                        ng = ts.ops.select(valid, g1 - g0, 0)
                        item = ts.ops.select(valid, item, 0)
                        v = item // NT
                        if ORDER:
                            # expert-major item order: the items of an expert's np passes occupy [fp*NT, (fp+np)*NT),
                            # ordered (tile, pass) with the pass fastest, so all passes of one weight tile run together
                            # and share its bytes through L2.
                            pv0 = ts.ops.select(valid, ts.gmem.load("u32", ts.ops.mad_wide(v, 4, act)), 0)
                            e = pv0 & 0xFFFF
                            fp = v - (pv0 >> 16)
                            ce = ts.ops.select(valid, ts.gmem.load("u32", ts.ops.mad_wide(e, 4, cnt)), 0)
                            npe = ts.ops.select(valid, (ce + (TPB - 1)) // TPB, 1)
                            loc = item - fp * NT
                            t = loc // npe
                            p = loc - t * npe
                            pv = e + p * 65536
                        else:
                            t = item - v * NT
                            pv = ts.ops.select(valid, ts.gmem.load("u32", ts.ops.mad_wide(v, 4, act)), 0)
                            e = pv & 0xFFFF
                            p = pv >> 16
                            ce = ts.ops.select(valid, ts.gmem.load("u32", ts.ops.mad_wide(e, 4, cnt)), 0)
                        ntok = ts.ops.select(valid, ts.minimum(ce - p * TPB, TPB, dtype="u32"), 0)
                        toks = []
                        for j in range(TPB):
                            jj = ts.ops.select(j < ntok, p * TPB + j, p * TPB)
                            pk = ts.gmem.load("u32", ts.ops.mad_wide(e * CAP + jj, 4, rows))
                            toks.append(pk // TOPK if is_g1 else pk)
                        for gg in ts.range(ng):
                            g = g0 + gg
                            for h in range(SPG):
                                st = seq % STAGES
                                ph = (seq // STAGES) & 1
                                if seq >= STAGES:
                                    empty.at(st, phase=ph ^ 1).wait()
                                ts.shared.store(msm + st * 16, (pv, t, ce, ng), dtype="u32", width=4)
                                sbytes = SSTAGE * 4 if h == SPG - 1 else 0
                                full[st].expect_tx(STAGE_W * 4 + sbytes + ntok * ((XROW + REC) * 4))
                                if h == SPG - 1:
                                    srow = e * (G * NS) + g * NS
                                    dsm = ssm + st * SSTAGE * 4
                                    if is_g1 and SMAP:
                                        ts.tma.load_async(dsm, smap, (0, t, 0, e * G + g), full[st])
                                    elif is_g1:
                                        ts.tma.load_async_bytes(dsm, ts.ops.mad_wide(srow + t * 256, 2, s), 512, full[st])
                                        ts.tma.load_async_bytes(dsm + 512, ts.ops.mad_wide(srow + I2 + t * 256, 2, s),
                                                                512, full[st])
                                    else:
                                        ts.tma.load_async_bytes(dsm, ts.ops.mad_wide(srow + t * 512, 2, s), 1024, full[st])
                                if TMAP:
                                    d = wsm + st * (STAGE_W * 4)
                                    if is_g1:
                                        ts.tma.load_async(d, wmap, (0, 2 * t, 0, e * (K1 // 16) + g * 8 + h * RPS), full[st],
                                                          cache=_WCACHE)
                                    else:
                                        ts.tma.load_async(d, wmap, (0, 4 * t, e * (K2 // 16) + g * 8 + h * RPS), full[st],
                                                          cache=_WCACHE)
                                else:
                                    for r in range(RPS):
                                        wrow = e * WE + (g * 8 + h * RPS + r) * WPR
                                        d = wsm + (st * STAGE_W + r * SEG) * 4
                                        if is_g1:
                                            ts.tma.load_async_bytes(d, ts.ops.mad_wide(wrow + t * 384, 4, w), 1536, full[st])
                                            ts.tma.load_async_bytes(d + 1536, ts.ops.mad_wide(wrow + (I2 // 64) * 96 + t * 384, 4, w),
                                                                    1536, full[st])
                                        else:
                                            ts.tma.load_async_bytes(d, ts.ops.mad_wide(wrow + t * 768, 4, w), 3072, full[st])
                                if PDL and not is_g1:
                                    if seq == 0:
                                        ts.pdl.wait()  # the inter records of _v3_swiglu_k; weights already in flight
                                for j in range(TPB):
                                    if j < ntok:
                                        ts.tma.load_async_bytes(xsm + (st * STAGE_X + (j // TPP) * PSTR + 2 * (j % TPP) * XROW) * 4,
                                                                ts.ops.mad_wide((toks[j] * G + g) * REC2, 4, x),
                                                                (XROW + REC) * 4, full[st])
                                seq = seq + 1
                        if ng == 0:
                            # no chunk left: a stage with ng = 0 tells the consumers to stop
                            st = seq % STAGES
                            ph = (seq // STAGES) & 1
                            if seq >= STAGES:
                                empty.at(st, phase=ph ^ 1).wait()
                            ts.shared.store(msm + st * 16, (pv, t, ce, ng), dtype="u32", width=4)
                            full[st].arrive()
                        active = ts.ops.select(valid, 1, 0)
            else:
                grow = lane >> 2
                if is_g1:
                    isup = warp >> 2
                    part = warp & 3
                    woff = isup * 384 + part * 96
                    sloc = isup * 256 + part * 64 + grow * 8
                else:
                    woff = warp * 96
                    sloc = warp * 64 + grow * 8
                kc = (ts.shared.load("u32", kbuf.element_addr(0)),
                      ts.ops.bitcast(ts.shared.load("u32", kbuf.element_addr(1)), "f16x2"),
                      ts.ops.bitcast(ts.shared.load("u32", kbuf.element_addr(2)), "f16x2"),
                      ts.shared.load("u32", kbuf.element_addr(4)), ts.shared.load("u32", kbuf.element_addr(5)))
                zero = ts.ops.constant(0.0, dtype="f32")
                seq = bid - bid
                active = seq + 1
                while active != 0:
                    st0 = seq % STAGES
                    full.at(st0, phase=(seq // STAGES) & 1).wait()
                    mv = ts.shared.load("u32", msm + st0 * 16, width=4)
                    pv = mv[0]
                    t = mv[1]
                    ce = mv[2]
                    ng = mv[3]
                    active = ts.ops.select(ng > 0, 1, 0)
                    e = pv & 0xFFFF
                    p = pv >> 16
                    if is_g1:
                        ncol = isup * I2 + (t * 4 + part) * 64
                    else:
                        ncol = (t * 8 + warp) * 64
                    # passes of this block with picks (warp-uniform): one specialization per count
                    nvp = ts.minimum((ce - p * TPB + (TPP - 1)) // TPP, PB, dtype="u32")
                    if PB == 1:
                        acc, seq = _run_item(1, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                    elif PB == 2:
                        if nvp > 1:
                            acc, seq = _run_item(2, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        else:
                            acc, seq = _run_item(1, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                    elif PB == 3:
                        if nvp > 2:
                            acc, seq = _run_item(3, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        elif nvp > 1:
                            acc, seq = _run_item(2, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        else:
                            acc, seq = _run_item(1, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                    else:
                        if nvp > 3:
                            acc, seq = _run_item(4, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        elif nvp > 2:
                            acc, seq = _run_item(4 if MERGE else 3, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        elif nvp > 1:
                            acc, seq = _run_item(2, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                        else:
                            acc, seq = _run_item(1, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero)
                    for jp in range(PB):
                        _flush(acc[jp], (p * PB + jp) * TPP + (lane & 3), ce, e, ncol, grow, rows, tw, dst, is_g1)
        return gemm


    @ts.inline
    def _run_item(NPB, ng, seq, full, empty, wsm, xsm, ssm, woff, lane, kc, sloc, zero):
        """All 128-K groups of one work item for NPB of its passes (the decode of each stage feeds NPB passes' MMAs);
        returns per pass [q][row half] outputs for PB passes (the unused ones zero)."""
        merged = MERGE and (NPB == 2 or NPB == 4)
        NA = NPB // 2 if merged else NPB
        acc = [[[zero, zero, zero, zero] for _ in range(4)] for _ in range(NA)]
        for gg in ts.range(ng):
            pa = None
            for h in range(SPG):
                st = seq % STAGES
                ph = (seq // STAGES) & 1
                full.at(st, phase=ph).wait()
                if h == SPG - 1:
                    sv = ts.shared.load("u32", ssm + (st * SSTAGE * 2 + sloc) * 2, width=4)
                if merged:
                    pa = _consume(wsm, xsm, st, woff, lane, kc, h, pa, -NA)
                else:
                    pa = _consume(wsm, xsm, st, woff, lane, kc, h, pa, NPB)
                empty[st].arrive()
                seq = seq + 1
            sc = []
            for i in range(4):
                slo, shi = ts.ops.unpack(ts.ops.bitcast(sv[i], "bf16x2"))
                sc.append(slo)
                sc.append(shi)
            for jp in range(NA):
                for q in range(4):
                    for j in range(4):
                        acc[jp][q][j] = ts.fma(pa[jp][q][j], sc[2 * q + (j >> 1)], acc[jp][q][j])
        if merged:
            out = [[[acc[jp >> 1][q][2 * hh + (jp & 1)] for hh in range(2)] for q in range(4)] for jp in range(NPB)]
        else:
            out = [[[acc[jp][q][2 * hh] + acc[jp][q][2 * hh + 1] for hh in range(2)] for q in range(4)] for jp in range(NPB)]
        for jp in range(NPB, PB):
            out.append([[zero, zero] for _ in range(4)])
        return out, seq


    @ts.inline
    def _flush(acc, bo, ce, e, ncol, grow, rows, tw, dst, is_g1):
                    if bo < ce:
                        ro = ts.gmem.load("u32", ts.ops.mad_wide(e * CAP + bo, 4, rows))
                        if is_g1:
                            for q in range(4):
                                for h in range(2):
                                    n = ncol + 16 * q + 8 * h + grow
                                    ts.gmem.reduce(ts.ops.mad_wide(ro * N1 + n, 4, dst), acc[q][h],
                                                   dtype="f32", order="relaxed", scope="gpu")
                        else:
                            wt = ts.gmem.load("f32", ts.ops.mad_wide(ro, 4, tw))
                            tok = ro // TOPK
                            for q in range(4):
                                for h in range(2):
                                    n = ncol + 16 * q + 8 * h + grow
                                    ts.gmem.reduce(ts.ops.mad_wide(tok * N2 + n, 4, dst), acc[q][h] * wt,
                                                   dtype="f32", order="relaxed", scope="gpu")

    return _v3_prep_k, _make_gemm, SMEM


EW_CTAS = 512


@ts.kernel(maxntid=(256, 1, 1))
def _v3_swiglu_k(gu, inter, m, limit):
    """inter records (pick, group) = silu(min(g, L)) * clamp(u, -L, L) with g, u rounded to bf16 first, result
    rounded to bf16, written in the permuted record layout with its correction."""
    if PDL:
        ts.pdl.wait()
        ts.pdl.arrive()
    total = m * (TOPK * G2)
    wstride = EW_CTAS * 8
    lane = ts.arch.thread_idx_x() & 31
    for itr in ts.range((total + wstride - 1) // wstride):
        rec = ts.arch.block_idx_x() * 8 + (ts.arch.thread_idx_x() >> 5) + itr * wstride
        if rec < total:
            r = rec // G2
            gq = rec - r * G2
            c = gq * 32 + lane
            gv = ts.gmem.load("f32", ts.ops.mad_wide(r * (N1 // 4) + c, 16, gu), width=4)
            uv = ts.gmem.load("f32", ts.ops.mad_wide(r * (N1 // 4) + I2 // 4 + c, 16, gu), width=4)
            res = []
            for k in range(4):
                g = ts.ops.convert(ts.ops.convert(gv[k], dtype="bf16"), dtype="f32")
                u = ts.ops.convert(ts.ops.convert(uv[k], dtype="bf16"), dtype="f32")
                g = ts.minimum(g, limit)
                u = ts.maximum(ts.minimum(u, limit), 0.0 - limit)
                den = 1.0 + ts.exp2(g * -1.4426950408889634)
                res.append(ts.ops.div(g, den) * u)
            p0 = ts.ops.bitcast(ts.ops.pack((res[0], res[1]), dtype="bf16"), "u32")
            p1 = ts.ops.bitcast(ts.ops.pack((res[2], res[3]), dtype="bf16"), "u32")
            _write_rec(inter, rec, lane, p0, p1)


@ts.kernel(maxntid=(256, 1, 1))
def _v3_cvt_k(osum, out, m):
    if PDL:
        ts.pdl.wait()
    total = m * (N2 // 4)
    stride = EW_CTAS * 256
    for itr in ts.range((total + stride - 1) // stride):
        i = ts.arch.block_idx_x() * 256 + ts.arch.thread_idx_x() + itr * stride
        if i < total:
            v = ts.gmem.load("f32", ts.ops.mad_wide(i, 16, osum), width=4)
            ts.gmem.store(ts.ops.mad_wide(i, 8, out),
                          (ts.ops.pack((v[0], v[1]), dtype="bf16"), ts.ops.pack((v[2], v[3]), dtype="bf16")),
                          dtype="bf16x2", width=2)


_SMS = None


def _num_sms():
    global _SMS
    if _SMS is None:
        _SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _SMS


_PK = dict(programmatic_stream_serialization=True, pdl_producer_release="explicit") if PDL else {}


def _make_decode_prog(NCTAS, PB):
    _v3_prep_k, _make_gemm, SMEM = _build(PB)
    g1 = _make_gemm(True, NCTAS)
    g2 = _make_gemm(False, NCTAS)

    @ts.jit
    def _decode_prog(m1map, m2map, smap, x, ids, tw, w1, s1, w2, s2, cnt, rows, act, nact, gu, inter, osum, out, xp, m,
                     nexp, limit, stream):
        _v3_prep_k(ids, cnt, rows, act, nact, gu, osum, x, xp, m, nexp).launch(grid=1 + ZCTAS, block=PREP_THREADS,
                                                                               stream=stream)
        g1(m1map, smap, w1, s1, xp, cnt, rows, act, nact, tw, gu).launch(grid=NCTAS, block=THREADS, shared_memory=SMEM,
                                                                   stream=stream, **_PK)
        _v3_swiglu_k(gu, inter, m, limit).launch(grid=EW_CTAS, block=256, stream=stream, **_PK)
        g2(m2map, smap, w2, s2, inter, cnt, rows, act, nact, tw, osum).launch(grid=NCTAS, block=THREADS,
                                                                        shared_memory=SMEM, stream=stream, **_PK)
        _v3_cvt_k(osum, out, m).launch(grid=EW_CTAS, block=256, stream=stream, **_PK)
    return _decode_prog


_PROG = {}
_WB = {}


def _wmaps(w1, w2, s1):
    """TMA maps over the packed weights (s32 words): gu box = 8 rows x (gate | up) x 384 words of one 256-col tile,
    dn box = 8 rows x 768 words of one 512-col tile; each lands in shared memory exactly as the row-by-row copies."""
    nexp = w1.size(0)
    key = nexp
    b = _WB.get(key)
    if b is None:
        b = (ts.TiledTensorMapBinding(dtype="s32", global_shape=(192, (I2 // 64) * 96 // 192, 2, nexp * (K1 // 16)),
                                      global_strides=(768, (I2 // 64) * 96 * 4, WPR1 * 4),
                                      box_shape=(192, 2, 2, RPS), l2_promotion_bytes=L2P),
             ts.TiledTensorMapBinding(dtype="s32", global_shape=(192, WPR2 // 192, nexp * (K2 // 16)),
                                      global_strides=(768, WPR2 * 4), box_shape=(192, 4, RPS), l2_promotion_bytes=L2P))
        b = b + (ts.TiledTensorMapBinding(dtype="bf16", global_shape=(256, T1, 2, nexp * G1),
                                          global_strides=(512, I2 * 2, N1 * 2), box_shape=(256, 1, 2, 1)),)
        _WB[key] = b
    return b[0].bind(w1.data_ptr()), b[1].bind(w2.data_ptr()), b[2].bind(s1.data_ptr())


def _get_prog(m1map, m2map, smap, pb):
    prog = _PROG.get(pb)
    if prog is None:
        # ts.compile synchronises the context, which is illegal during CUDA-graph capture: compile every variant at
        # the first (eager) call, so a later first use of the other size range inside a capture finds it ready.
        ptr = ts.compiler.KernelArgument.pointer(4096)
        u = ts.compiler.KernelArgument("u32", 1)
        f = ts.compiler.KernelArgument("f32", 10.0)
        for v in (PB_LO, PB_HI):
            if v not in _PROG:
                _PROG[v] = ts.compile(_make_decode_prog(CPS * _num_sms(), v), m1map, m2map, smap, ptr, ptr, ptr, ptr,
                                      ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, u, u, f, 0,
                                      target="sm103a")
        prog = _PROG[pb]
    return prog


def moe_decode_d192(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, w1: torch.Tensor,
                  s1: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, cnt: torch.Tensor, rows: torch.Tensor,
                  act: torch.Tensor, nact: torch.Tensor, gu: torch.Tensor, inter: torch.Tensor, osum: torch.Tensor,
                  output: torch.Tensor, xp: torch.Tensor, m: int, nexp: int, limit: float) -> None:
    m1map, m2map, smap = _wmaps(w1, w2, s1)
    # PB (passes per weight decode) by size range: 2 up to 128 tokens, 4 above (most experts have 3+ passes there)
    _get_prog(m1map, m2map, smap, PB_HI if m > PB_SPLIT else PB_LO)(m1map, m2map, smap, x, topk_ids, topk_weights, w1, s1, w2, s2, cnt, rows, act, nact, gu,
                            inter, osum, output, xp, m, nexp, limit, torch.cuda.current_stream().cuda_stream)


#: Each Tessella kernel this file defines, with the arguments it writes.
KERNELS = {"moe_decode_d192": ("cnt", "rows", "act", "nact", "gu", "inter", "osum", "output", "xp")}


def _clamp_limit(self):
    cfg = getattr(self, "activation_config", None)
    limit = None if cfg is None else cfg.clamp_limit
    return 3.0e38 if limit is None else float(limit)


def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts, expert_map,
          a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input) -> None:
    m = topk_ids.size(0)
    if len(_PROG) < 2 and w1.size(0) <= 512 and not torch.cuda.is_current_stream_capturing():
        # warm up on ANY eager call (also the delegated m<=8 / m>192 ones): compile both variants now, so no later
        # first use can land inside a CUDA-graph capture (ts.compile synchronises the context).
        _get_prog(*_wmaps(w1, w2, self.quant_config.w1_scale), PB_LO)
    if (NEW_MIN <= m <= DECODE_MAX and expert_tokens_meta is None and expert_map is None and a1q_scale is None
            and w1.size(0) <= 512 and topk_ids.size(1) == TOPK and activation == MoEActivation.SILU
            and not apply_router_weight_on_input and hidden_states.dtype == torch.bfloat16
            and (len(_PROG) == 2 or not torch.cuda.is_current_stream_capturing())):
        # (a first call inside a CUDA-graph capture cannot compile: it takes the engine's path below instead)
        x = hidden_states.view(-1, hidden_states.size(-1))
        nexp = w1.size(0)
        dev = x.device
        cnt = torch.empty(nexp, dtype=torch.int32, device=dev)
        rows = torch.empty(nexp * CAP, dtype=torch.int32, device=dev)
        act = torch.empty(m * TOPK, dtype=torch.int32, device=dev)
        nact = torch.empty(4, dtype=torch.int32, device=dev)
        gu = torch.empty(m * TOPK, N1, dtype=torch.float32, device=dev)
        inter = torch.empty(m * TOPK * G2 * REC2, dtype=torch.int32, device=dev)
        xp = torch.empty(m * G1 * REC2, dtype=torch.int32, device=dev)
        osum = torch.empty(m, N2, dtype=torch.float32, device=dev)
        moe_decode_d192(x, topk_ids, topk_weights, w1, self.quant_config.w1_scale, w2, self.quant_config.w2_scale,
                      cnt, rows, act, nact, gu, inter, osum, output, xp, m, nexp, _clamp_limit(self))
        int3_moe_paths.record("tessella-decode", m)
        return
    if m <= 128:
        _v3.apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
                  expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
                  apply_router_weight_on_input)
        return
    _v2.apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation, global_num_experts,
              expert_map, a1q_scale, a2_scale, workspace13, workspace2, expert_tokens_meta,
              apply_router_weight_on_input)
