# GeometricAGI's vLLM fork

This file is for developers joining GeometricAGI to work on its fork of vLLM. The top-level
`README.md` is upstream's and is left untouched so that upstream ports don't conflict. For vLLM
itself (architecture, engine arguments, contributing) read the
[upstream docs](https://docs.vllm.ai/) and [`AGENTS.md`](AGENTS.md). This file covers only what
the fork adds, why, who works on it, and how to work on it.

## Why the fork exists

GeometricAGI serves its own quantized checkpoints through
[geo-serving](https://github.com/GeometricAGI/geo-serving), one engine per GPU:

- **DeepSeek-V4.1-Flash** (`Geometric-AI/DeepSeek-V4.1-Flash-1017-vLLM-B300`): INT3 routed experts
  in 32 of 40 layers, DSpark speculative decoding, 1M-token context, long agent sessions. Runs in
  production on B300.
- **GLM-5.3-Flash**: `geoquant_glm53_mixed` quantization with INT4 routed experts and the DFlash 2
  drafter. Runs in production on B300.
- **Qwen3.8-27B**: W4A4 with MTP, on one RTX PRO 6000 (SM120). Tested, not yet in production.

Upstream vLLM already runs these model families: `deepseek_v41`, `glm5next`, DSpark, Humming and
Engram are all in upstream v0.35.0. The quantization formats come from geo-quant's
`vllm_geoquant` plugin, which ships with the checkpoint, not from this fork. **What the fork adds
is speed and fit for these checkpoints on this hardware under this traffic.** That means faster
low-bit MoE kernels, loading DeepSeek-V4.1 within one B300 host's memory, prefix-cache behaviour
for interleaved multi-turn agent chats, speculative-decoding and GDN improvements, and a few
operational features.

There is one hard constraint. **The fork changes only Python.** geo-serving's image recipes
install a fork release over upstream's precompiled wheel, and they fail the build if `csrc`,
`cmake`, `setup.py`, `requirements` or any `*.cu/*.cuh/*.cc/*.cpp/*.h` file differs from the
upstream tag (see `images/deepseek-v4.1-flash/Dockerfile` in geo-serving). New kernels are
therefore written in Tessella/TKDSL, in Triton, or as CUDA source compiled at runtime
([#91](https://github.com/GeometricAGI/vllm/pull/91) uses `load_inline`).

## What it adds beyond upstream

The numbers below come from the linked PRs and releases. Most are from one B300 unless stated.

### Low-bit MoE expert kernels (B300)

The largest gains come from replacing upstream's MoE expert paths for the two production models.
The kernel files are **not imported by vLLM code**. Each has a `lattice_wiring/<key>.json` and a
`<key>.py` task file that names a `CALL_SITE`. The Lattice vLLM plugin, a `vllm.general_plugins`
entry point in GeometricAGI/lattice's `lattice-engines` package, wires them in at startup and
checks every case against the original before CUDA-graph capture. Without the plugin, upstream's
path runs.

| Wiring key (`lattice_wiring/`) | Replaces | Steps it serves | Evidence |
| --- | --- | --- | --- |
| `int3_humming_moe_9641f91d5028` (TKDSL) | `HummingIndexedExperts.apply` | DS-V4.1 INT3 decode at 64 tokens or fewer, prefill at 8,448 or more | 1.29x whole-system ([#54](https://github.com/GeometricAGI/vllm/pull/54)). Steps of 65 to 8,447 tokens go back to Humming, which removed a slowdown under spec decode: 1,326 to 2,110 tok/s at 32 concurrent ([#70](https://github.com/GeometricAGI/vllm/pull/70)) |
| `int3_moe_v3_a71f42c89216` (TKDSL) | same | DS-V4.1 INT3 decode up to 128 tokens | 1.32x ([#67](https://github.com/GeometricAGI/vllm/pull/67)). Raised from 64 to 128 tokens for DSpark verify steps: +34% decode at 32 concurrent ([#78](https://github.com/GeometricAGI/vllm/pull/78)) |
| `int3_moe_decode192_tessella_5f6f1070824c` (Tessella, `layer: 1`) | same, installed after v3 | DS-V4.1 INT3, 9 to 192 tokens | 1.08x whole-system ([#108](https://github.com/GeometricAGI/vllm/pull/108)). +9% at 32 concurrent in staging ([v0.34.0+geo.4](https://github.com/GeometricAGI/vllm/releases/tag/v0.34.0%2Bgeo.4)) |
| `glm53_int4_moe_988ef9336ee6` (Tessella) | `MarlinExperts.apply` | GLM-5.3 INT4 shapes only; 129 to 699 tokens and above 11,264 stay on Marlin | 1.35x output at 16 concurrent ([#107](https://github.com/GeometricAGI/vllm/pull/107)). In production, 846 to 1,420 tok/s on one VM (+68%) (v0.34.0+geo.4 release notes) |

Related changes:

- `int3_moe_paths.py` logs which kernel family serves each step size: `tessella-decode`,
  `tkdsl-v3-decode`, `humming` and others
  ([#109](https://github.com/GeometricAGI/vllm/pull/109)).
- `VLLM_HUMMING_MOE_EXPERT_CV` (opt-in) builds Humming's tile tables for DeepSeek-V4.1's skewed
  routing. It is about 1% end to end, and it failed the quality gate in combination with the
  128-token v3 kernels, so leave it unset ([#78](https://github.com/GeometricAGI/vllm/pull/78)).
- Open: [#112](https://github.com/GeometricAGI/vllm/pull/112), faster GLM INT4 kernels (1.40x
  against Marlin).
- **Deployment trap:** Tessella kernel files import `tessella` when the plugin loads them. An
  image with the plugin must therefore install Tessella and Strata, or the engine will not start
  ([#110](https://github.com/GeometricAGI/vllm/pull/110)). The plugin must also be at
  GeometricAGI/lattice#73 or later, which installs entries by `layer`.

### Speculative decoding and GDN (MTP)

- **GDN deferred state commit** (Qwen3.8-27B MTP). `VLLM_GDN_DEFERRED_STATE_COMMIT=1` (off by
  default) stores the recurrent state once per step and replays accepted drafts
  ([#91](https://github.com/GeometricAGI/vllm/pull/91)). Compact state, on by default with #91,
  keeps two state blocks per request instead of K+1. That raised the KV cache from 1.12M to 1.36M
  tokens on an RTX PRO 6000 ([#98](https://github.com/GeometricAGI/vllm/pull/98)). The gain
  depends on memory bandwidth: +8% on RTX PRO 6000, about 1% on H200, none on B300
  (`benchmarks/kernels/gdn_deferred_commit/README.md`). Files:
  `vllm/model_executor/layers/mamba/ops/gdn_deferred_commit{,_cuda}.py`,
  `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`,
  `vllm/v1/attention/backends/gdn_attn.py`.
- **DSpark suffix extension**, open, not in any release. It extends drafts by copying from the
  request's own history: median TPOT is 7 to 9% lower on agent replays
  ([#102](https://github.com/GeometricAGI/vllm/pull/102)), and its kernels are moved into the
  captured graph ([#105](https://github.com/GeometricAGI/vllm/pull/105), merged into #102's
  branch). The geo.4 release notes say it is "held for a data-handling check".
- **DFly2 drafters**, open, for A/B tests against DSpark and DFlash 2. These are ports of the open
  upstream PRs vllm-project/vllm#70137 and #70843, for DeepSeek-V4.1
  ([#89](https://github.com/GeometricAGI/vllm/pull/89)) and GLM-5.3-Flash
  ([#90](https://github.com/GeometricAGI/vllm/pull/90)).

### KV cache, prefix caching and attention

- **Sub-block prefix-cache hits for sliding-window groups.** This backports the open upstream PR
  vllm-project/vllm#67547 ([#83](https://github.com/GeometricAGI/vllm/pull/83),
  [#84](https://github.com/GeometricAGI/vllm/pull/84)). GLM-5.3's DFlash 2 drafter has
  sliding-window layers. With `--prefix-match-unit 128`, the follow-up-turn hit rate rose from
  70.6% to 90.1% and TTFT p50 fell 38%. Upstream v0.35.0 refuses that flag without the backport
  ([#111](https://github.com/GeometricAGI/vllm/pull/111)). Main file:
  `vllm/v1/core/single_type_kv_cache_manager.py`.
- **Mamba "align" prefills no longer stall** when decodes leave less than a block of budget.
  GLM-5.3 TTFT was about 8x worse at `--max-num-batched-tokens 9216`
  ([#85](https://github.com/GeometricAGI/vllm/pull/85),
  [#87](https://github.com/GeometricAGI/vllm/pull/87)). The closest upstream PR, #64161, is still
  open.
- **Evict superseded prompt tails first.** Interleaved small chats on GLM-5.3 went from 41.7% to
  80.9% of later-turn tokens cached (`vllm/v1/core/block_pool.py`,
  [#92](https://github.com/GeometricAGI/vllm/pull/92)).
- **FP8-KV split prefill.** `VLLM_FLASHINFER_FP8KV_SPLIT_PREFILL=1` (opt-in) gave +3.2% on
  SM120 on #96's "Brave 16:1" workload. It does not apply on SM10x (`vllm/v1/attention/backends/flashinfer.py`,
  [#96](https://github.com/GeometricAGI/vllm/pull/96)).
- **Row-bounded DSA decode candidate mask.** The mask kernel went from 165.9 to 18.5 µs at 128
  rows and 8k context. The end-to-end change is within noise
  (`vllm/model_executor/kernels/attention/dsa/candidate_blocks.py`,
  [#99](https://github.com/GeometricAGI/vllm/pull/99)).

### Loading DeepSeek-V4.1-Flash on one B300

DeepSeek-V4.1 pins two Engram tables of about 94 GiB each in host memory, and the checkpoint is
418 GiB.

- Sequential shard reads, a drafter that loads only its own shards, and chunked INT3 conversion.
  Weights load in 457 to 496 s instead of 1,065 to 1,121 s, and conversion peaks at 11.9 GiB
  instead of 47.3 GiB ([#72](https://github.com/GeometricAGI/vllm/pull/72)).
- `EngramConfig.shared_store` lets the servers on one host share one memfd copy of each table
  ([#73](https://github.com/GeometricAGI/vllm/pull/73),
  [#77](https://github.com/GeometricAGI/vllm/pull/77);
  `vllm/models/deepseek_v41/common/engram_store.py`).
- Direct-I/O reads of the Engram tables let the model load in a 250 GiB container that counts
  page cache ([#81](https://github.com/GeometricAGI/vllm/pull/81)). Reads run in parallel through
  `VLLM_ENGRAM_READ_THREADS` ([#94](https://github.com/GeometricAGI/vllm/pull/94);
  `vllm/model_executor/model_loader/direct_read.py`).

### Chat front end and API

- Cheaper DeepSeek-V4.1 rendering on long agent histories
  ([#95](https://github.com/GeometricAGI/vllm/pull/95),
  [#97](https://github.com/GeometricAGI/vllm/pull/97); `vllm/tokenizers/deepseek_v41*.py`).
- `VLLM_EXTRA_API_KEYS` adds keys the server accepts, so the engine key can be rotated without an
  outage. Only the Python front end reads it, not the Rust one
  ([#101](https://github.com/GeometricAGI/vllm/pull/101)).
- **A data-handling rule to know.** The prefix token store
  ([#93](https://github.com/GeometricAGI/vllm/pull/93)) was removed
  ([#100](https://github.com/GeometricAGI/vllm/pull/100)) because "our data processing
  agreements allow prompt content to be kept only as an in-memory KV cache". Don't add anything
  that keeps prompt text or token ids outside the KV cache.

### Fork tooling

- `.github/workflows/sync-release.yml` and `.github/workflows/scripts/sync_release.sh`. A daily
  job cherry-picks the commits on `main` that upstream lacks onto each new stable upstream tag
  and publishes `vX.Y.Z+geo.N` ([#35](https://github.com/GeometricAGI/vllm/pull/35)).
- `.github/ISSUE_TEMPLATE/lattice-optimize-*.yml` and `.optimize.yml` let an issue start a Lattice
  optimization run. Lattice's GitHub App (`app/geometric`) then opens the "Optimize: ..." PRs
  ([#16](https://github.com/GeometricAGI/vllm/pull/16),
  [#24](https://github.com/GeometricAGI/vllm/pull/24)).

## Upstream status

**None of the fork's changes have been proposed upstream.** Two upstream PRs from fork
contributors exist, and both were opened by mistake and closed:
<https://github.com/vllm-project/vllm/pull/61840> (an empty template) and
<https://github.com/vllm-project/vllm/pull/72767> ("Opened against the wrong repository"). The
checkout has an `upstream` remote, so `gh pr create` can default to vllm-project/vllm. Always pass
`-R GeometricAGI/vllm`.

The fork also carries or ports open upstream PRs: #67547 (as #84), and #70137 and #70843 (as the
open #89 and #90). Drop each carried copy once upstream merges its PR.

The changes below look upstreamable because they are generic and small. This is my assessment;
no PR or issue says so:

- #99 (candidate mask)
- #92 (tail eviction)
- #87 (Mamba align, which overlaps upstream #64161)
- #101 (extra API keys)
- #81/#94 (direct-I/O Engram load)
- #97 (tool-message copy)

Less likely candidates are the Lattice/Tessella kernels, which depend on GeometricAGI's internal
Tessella, Strata and Lattice, and #91, whose CUDA is compiled at runtime only to avoid the
native-source guard.

## Branches and releases

| Branch or tag | Purpose |
| --- | --- |
| `geo/v0.35-port` | **Newest.** v0.34's fork commits carried onto upstream v0.35.0. Tagged `v0.35.0+geo.1`, a pre-release that has not run on a GPU as this build. [#111](https://github.com/GeometricAGI/vllm/pull/111) (merged 2026-12-10) fixes what a B300 run found, and lists the checks needed before `geo.2` |
| `geo/v0.34-port` | **What production runs.** `v0.34.0+geo.4` has served DeepSeek-V4.1-Flash and GLM-5.3-Flash on B300 since 2026-12-09, and geo-serving's Dockerfiles pin it. Most recent PRs target this branch |
| `release/vX.Y.Z` | Created by the sync workflow from `main` for v0.31.0 to v0.33.0, and force-pushed on each run. `release/v0.34.0` was tagged geo.1 by hand and later served as the base for Lattice runs (#108, #109), then merged into `geo/v0.34-port` ([#110](https://github.com/GeometricAGI/vllm/pull/110)) |
| `main` | Upstream main plus the fork's commits, last updated 2026-11-24. Until v0.33, work landed here and was carried to release branches ("Carry #72 and #73 on main, for the next release", [#74](https://github.com/GeometricAGI/vllm/pull/74)) |
| `vX.Y.Z+geo.N` tags | One GitHub release each. `N` increases with each rebuild on the same upstream tag |
| Person or feature branches | `pramodith/*`, `emmanuel/*`, `csrak/*`, `fix/*`, `geometric/*` (Lattice bot) |

**How a new upstream release is ported.** The steps below are inferred from
[#88](https://github.com/GeometricAGI/vllm/pull/88), [#110](https://github.com/GeometricAGI/vllm/pull/110),
[#111](https://github.com/GeometricAGI/vllm/pull/111) and the
[v0.34.0+geo.1](https://github.com/GeometricAGI/vllm/releases/tag/v0.34.0%2Bgeo.1) and
[v0.35.0+geo.1](https://github.com/GeometricAGI/vllm/releases/tag/v0.35.0%2Bgeo.1) release notes.

1. Branch `geo/vX.Y-port` from the upstream tag. `geo/v0.34-port` started on an rc and was rebased
   onto the final tag.
2. Cherry-pick the previous port's fork commits in order, adapting each one to the upstream API
   changes and noting the adaptation in the commit.
3. Fix what breaks in a PR against the port branch.
4. Check that native sources still equal upstream's.
5. Tag `vX.Y.Z+geo.N` and publish a release whose notes list what was resolved, what was
   validated, and what was not.
6. geo-serving pins the tag and its commit in an image PR, then stages and rolls it out.

The sync workflow can no longer do this automatically: cherry-picking #74 conflicts on v0.34.0 and
v0.35.0 (issues [#80](https://github.com/GeometricAGI/vllm/issues/80) and
[#106](https://github.com/GeometricAGI/vllm/issues/106) are open). Since v0.34, releases are built
by hand. To move a fix between lines, open a "Carry #N onto <branch>" PR.

**Which branch to target.** Recent practice:

- Changes for production go to `geo/v0.34-port`, as the open
  [#112](https://github.com/GeometricAGI/vllm/pull/112) does.
- Fixes to the v0.35 port go to `geo/v0.35-port`.

Whether new feature work should now start on `geo/v0.35-port` is not stated anywhere; ask before
opening a PR (see Open questions).

## Who works on it

This covers PR and commit authorship from 2026-10-11 to 2026-12-10.

| GitHub login | Areas |
| --- | --- |
| `pramodith` | DS-V4.1 INT3 MoE wiring and Humming (#62, #70, #78, #109), Engram shared store (#73, #77), DS-V4.1 load and render (#93, #94, #95), DSpark suffix (#102, #105), DFly2 ports (#89, #90), candidate mask (#99), release sync and Lattice issue forms (#35–#37, #24), the v0.35 port (#111). Listed as the `.optimize.yml` approver |
| `DeanoC` | DS-V4.1 loading (#72, #81, #82), prefix-cache tail eviction (#92), front-end trims (#97), prefix-store removal (#100), `VLLM_EXTRA_API_KEYS` (#101), DS-V4.1 on SM120 (open #75), the v0.34 port rebase and carries (#110). Merges most PRs |
| `emmanuelalo52` | Sliding-window prefix-cache backport (#83, #84), Mamba align stall (#85, #87), carrying fixes onto v0.34 (#88), GDN deferred commit and compact state (#91, #98), FP8-KV split prefill (#96) |
| `csrak` | GLM-5.3-Flash INT4 MoE on Tessella (#107, open #112) |
| `app/geometric` | Lattice's bot: "Optimize: ..." PRs (#54, #67, #108) |
| `geometric-release-bot` | Commits and tags from the sync workflow |

## How it fits with the other repos

```text
geo-quant ──produces──> quantized checkpoints (INT3 / INT4 / W4A4) + vllm_geoquant plugin (in the HF repo)
                                   │
tessella (+ strata) ──kernels──> lattice ──opens "Optimize:" PRs, adds lattice_wiring/──> this fork
                                   │ (Lattice vLLM plugin wires kernels in at engine start)
this fork ──tag vX.Y.Z+geo.N──> geo-serving images/<model>/Dockerfile
                                   (upstream vllm-openai base + upstream precompiled wheel
                                    + this fork's Python + lattice_wiring/ + plugin, tessella, strata)
                                   └─> profiles/<model>.json engine arguments, gateway, routers
```

- **geo-serving** decides the engine arguments and environment variables. Its
  `docs/profiles/*.md` explain every flag with evidence, so read those before changing defaults
  here. `docs/build-an-engine-image.md` describes the image build.
- **tessella** is the typed kernel language behind the Tessella MoE kernels.
- **geo-quant** produces the checkpoints and the `vllm_geoquant` quantization plugin.

## Getting started

1. **Environment.** Follow [`AGENTS.md`](AGENTS.md) and
   [`docs/contributing/agent-workflow.md`](docs/contributing/agent-workflow.md). Use `uv` and
   `.venv/bin/python`, never system `python3`, and do an editable install with
   `VLLM_USE_PRECOMPILED=1 uv pip install -e . --torch-backend=auto`. Precompiled binaries are
   correct because the fork changes no native code.
2. **Keep native sources equal to upstream.** This is the same check geo-serving's build runs,
   shown here for the v0.35 line:

   ```bash
   git diff --quiet v0.35.0 HEAD -- csrc cmake CMakeLists.txt setup.py pyproject.toml requirements rust rust-toolchain.toml tools/build_rust.py vllm/third_party vllm/vllm_flash_attn '*.cu' '*.cuh' '*.cc' '*.cpp' '*.c' '*.h' '*.hpp' && echo OK
   ```

3. **Run the fork's tests.** The fork's GitHub workflows skip on its PRs because they are gated to
   `vllm-project`, so no CI runs them. Run them yourself and paste the results into the PR, as
   #88 and #111 do.
   - CPU, as run for v0.35.0+geo.1 (the `VLLM_TARGET_DEVICE=cpu` form is from #111):

     ```bash
     VLLM_TARGET_DEVICE=cpu .venv/bin/python -m pytest -q tests/v1/core/prefix_cache/test_interleaved_chat_turns.py tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py tests/v1/core/test_single_type_kv_cache_manager.py tests/v1/core/test_mamba_align_chunk_split.py tests/tokenizers_/test_deepseek_v41.py tests/entrypoints/serve/middleware/test_authentication_middleware.py tests/quantization/test_humming_convert_chunks.py
     ```

   - GPU, or Linux direct I/O, as run on a B300 in #111: `tests/distributed/test_engram_node_store.py`,
     `tests/models/test_deepseek_v41_engram_weight_loader.py`,
     `tests/model_executor/model_loader/test_direct_read.py`,
     `tests/model_executor/test_weight_utils.py`, `tests/kernels/fla/test_gdn_deferred_commit.py`,
     `tests/kernels/mamba/test_gdn_fused_mtp.py`,
     `tests/kernels/attention/test_candidate_mask_strided.py`,
     `tests/v1/attention/test_flashinfer_fp8kv_split_prefill.py` (skips on SM10x) and
     `tests/v1/core/test_scheduler.py`.
   - The Lattice kernels are validated by Lattice's harness and by the plugin's startup check, not
     by pytest. Their PRs report harness scores and `lattice_engines compare` quality gates.
4. **Lint.** Run `pre-commit run`, per `AGENTS.md`. #88 notes that `check-test-tethering` already
   failed on the port for two fork test files.
5. **Writing a PR.** Follow the existing PRs:
   - target the port branch with `gh pr create -R GeometricAGI/vllm`;
   - use a plain-sentence title;
   - include Why/What (or Overview/Claims), Validation with numbers, and a "Not covered" list;
   - complete vLLM's `/pr-checklist`;
   - say which hardware each number came from.

## Where to find more

- PRs: <https://github.com/GeometricAGI/vllm/pulls?q=is%3Apr>. The bodies are the design docs.
  Start with #70, #78, #88, #107, #110 and #111.
- Releases and their notes: <https://github.com/GeometricAGI/vllm/releases>
- geo-serving: `docs/profiles/deepseek-v4.1-flash.md`, `glm-5.3-flash.md`, `qwen3.8-27b.md`,
  `docs/build-an-engine-image.md` and `docs/change-the-engine-key.md`
- Tessella: `README.md`, `docs/getting-started.md` and `docs/design.md`. Lattice:
  `packages/lattice-engines/README.md`, which explains the plugin and `lattice_wiring`
- In this repo: `benchmarks/kernels/gdn_deferred_commit/README.md`,
  `docs/features/speculative_decoding/mtp.md` (deferred commit) and
  `docs/features/quantization/quantized_kvcache.md` (FP8-KV split prefill)

## Open questions

- **Target branch for new work.** Is `geo/v0.35-port` now the default base, or `geo/v0.34-port`
  until `v0.35.0+geo.2` is validated? #112 and #102 still target v0.34.
- **`main` and the sync workflow.** `main` stopped on 2026-11-24, `.optimize.yml` still says
  `base: main`, and the sync workflow cherry-picks from `main` but fails on #74 (#80, #106). Are
  `main` and the workflow retired?
- **Stale "Latest" release.** GitHub marks `v0.34.0+geo.2` as "Latest" although `geo.4` is in
  production.
- **Stale PRs.** The open "Optimize: fused-mtp-input-rmsnorm" bot PRs against `main` (#21–#59), and
  #75 (DS-V4.1 on SM120, against `release/v0.33.0`): are they abandoned?
- **#102's data-handling check.** What does it involve, and who signs it off?
