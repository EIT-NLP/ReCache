# Capsule model configs

Sparse-summary / capsule training configs under `configs/models/`. **`enable_capsule`** is often set by the training CLI when it is omitted from JSON (e.g. `config_241`-`config_243`, partial templates).

| Config | Main features | Detailed explanation |
|--------|---------------|----------------------|
| `base_config.json` | New virtual token, interval pertool, full compression mask | Capsule as **new_token** with **virtual** vocab embedding; interval size `[8]`, **pertool** strategy; global positions; compression on; **all** layers/heads use compression mask. No `enable_capsule` in file -- set via trainer. |
| `compressor_config.json` | Multi-size interval, random mix, new token | **Fixed** interval sizes `[2,4,8]`, **step-random** mix; **new** token `<Sum>`; standard insert/visibility; illustrative autocompressor-style partitioning. |
| `gisting_config.json` | Window unit, window-bound gist | **Window** capsule unit (JSON key is misspelled `capsuel_unit`); **new** token `<GIST>`; insert **end** of window; **window** visibility for caps-to-raw. |
| `newtoken_config.json` | Fixed interval, new special token | **Fixed** interval size `[8]`; **new** token `<GIST>` with mean init; full insert/visibility block; no `position` block (defaults apply when merged). |
| `position_config.json` | Per-tool positions, no capsule insert | **Per_tool_local_positions**; **enable_compression: false** (no expansion); still **new_token** path with virtual token and interval metadata -- used to study position encoding without compression insert. |
| `config_00.json` | Capsule off, causal unit | **`enable_capsule: false`**; **`capsule_unit: causal`**; global positions; no interval/insert/token. Baseline **standard causal SFT** (no capsule machinery). |
| `config_10.json` | Tool isolation only | **`enable_capsule: true`** but **enable_compression: false**; **per_tool_self_attention**; global positions. Masks isolate tools without summary tokens or compression insert. |
| `config_11.json` | Tool isolation + local positions | Like `config_10` but **per_tool_local_positions: true**; still no compression insert. |
| `config_21.json` | Full interval compression, last token | **Existing_token** reuse; **last_token** summary; **interval** + **pertool** + **sequence** mix; interleaved insert; local visibility. Canonical **per-tool interval compression** recipe. |
| `config_22.json` | Last N tokens per tool | Same backbone as `config_21` but **`last_n_tokens`** with **`existing_token_n: 10`**. |
| `config_23.json` | Every N-th token per tool | Same backbone as `config_21` but **`every_n_tokens`** with **`existing_token_n: 10`**. |
| `config_241.json` | Attention top-k keys, backbone scorer | **`attention_topk_tokens`**, k=10; **`score_source: backbone`**; **causal** scoring mask; caches under `masks/cache_config_241`; optional external checkpoint path in file for overlay experiments. Training scripts set **`enable_capsule: true`**. |
| `config_242.json` | Attention top-k keys, checkpoint scorer | Same as `config_241` but **`score_source: checkpoint`** (separate frozen scorer from `score_checkpoint_path` + `score_config_path` overlay). |
| `config_243.json` | Attention top-k, scorer from config_11 run | Same as `config_242` but scorer checkpoint/config reference **`config_11`** paths (`data/outputs/config_11/...`, `config_11.json`). |
| `config_311.json` | Partial compression mask, layer 16 | Same capsule recipe as `config_21` plus **`compression_layers: [16]`**, **`compression_heads: all`** -- only layer 16 uses the full compression mask; other layers causal-only. |
| `config_312.json` | Dynamic layers/heads, naive | Extends `config_311` with **`compression_dynamic`**: **`naive_iter`**; **`topk_layers: 4`**, **`topk_heads: 999`** (all heads); first K layers, all heads. |
| `config_313.json` | Dynamic selection, cross-attention | Same as `config_311` + **`cross_attention`** dynamic mode; ranks layers/heads by in-tool attention mass (probe forward on scorer); all heads via large `topk_heads`. Supports `score_source: "backbone"` (default) or `"checkpoint"`. |
| `config_314.json` | Dynamic selection, cosine similarity | Same as `config_311` + **`cosine_similarity`** dynamic mode; top-4 layers by hidden-state cosine to last layer, all heads (`topk_heads: 999`). Supports `score_source: "backbone"` (default) or `"checkpoint"`. |
| `config_321.json` | Partial compression mask, head 8 | Same as `config_21` plus **`compression_layers: all`**, **`compression_heads: [8]`** -- only head 8 uses compression inside every layer. |
| `config_322.json` | Dynamic, all layers, naive | Extends `config_321` with **`naive_iter`**; **`topk_layers: 999`** (all layers), **`topk_heads: 1`** -- mirrors "all layers, pick one head" style. |
| `config_323.json` | Dynamic cross-attn, all layers | **`cross_attention`** with all layers (`topk_layers: 999`), **`topk_heads: 1`**. Supports `score_source: "backbone"` (default) or `"checkpoint"`. |
| `config_324.json` | Dynamic cosine, all layers | **`cosine_similarity`** with all layers (`topk_layers: 999`), **`topk_heads: 1`**. Supports `score_source: "backbone"` (default) or `"checkpoint"`. |

## Notes on `compression_dynamic`

- If `topk_layers` >= `num_hidden_layers` or `topk_heads` >= `num_attention_heads`, that axis is treated as **`all`** and scoring/probes for that axis are skipped where possible. Values like **`999`** are intentional "large enough" placeholders for typical model sizes.
- `cross_attention` and `cosine_similarity` modes support **`score_source`** (`"backbone"` or `"checkpoint"`), with optional `score_checkpoint_path` and `score_config_path` -- same pattern as `attention_topk` in config_241-243. Both subsystems share the same `_resolve_scorer` infrastructure.
- `naive_iter` does not require a scorer forward -- it just picks the first K layer/head indices.
