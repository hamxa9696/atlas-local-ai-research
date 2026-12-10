# GPU format sweep (4B on the AMD WX3200, Vulkan1, all layers, flash attention, 8-bit KV, -t 8)

Date: 2026-12-07 04:51. pp512 = reading speed, tg128 = writing speed (tokens/s). Speed only: re-packed
files have slightly lower quality than files made from the original model.

## Qwen3-4B-Q4_K_M.gguf (2381 MiB)

```
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         45.96 ± 0.01 |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           tg128 |          8.51 ± 0.02 |
```

## Qwen3-4B-IQ4_NL.gguf (2282 MiB)

```
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B IQ4_NL - 4.5 bpw      |   2.22 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         47.41 ± 0.06 |
| qwen3 4B IQ4_NL - 4.5 bpw      |   2.22 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           tg128 |          9.18 ± 0.01 |
```

## Qwen3-4B-Q3_K_M.gguf (1979 MiB)

```
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B Q3_K - Medium         |   1.93 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         42.03 ± 0.01 |
| qwen3 4B Q3_K - Medium         |   1.93 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           tg128 |          6.74 ± 0.01 |
```

## Qwen3-4B-Q4_0.gguf (2259 MiB)

```
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B Q4_0                  |   2.20 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         49.16 ± 0.02 |
| qwen3 4B Q4_0                  |   2.20 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           tg128 |          9.17 ± 0.02 |
```

## Qwen3-4B-Q4_K_S.gguf (2272 MiB)

```
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B Q4_K - Small          |   2.21 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         46.47 ± 0.01 |
| qwen3 4B Q4_K - Small          |   2.21 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           tg128 |          8.75 ± 0.01 |
```

