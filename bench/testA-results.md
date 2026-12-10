# Test A results (2026-12-04 18:09)


## 1.5B | AMD GPU, all layers

| model                          |       size |     params | backend    | ngl | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------------ | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | Vulkan     |  99 | Vulkan1      |           pp512 |        132.19 ± 0.12 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | Vulkan     |  99 | Vulkan1      |           tg128 |         18.25 ± 0.02 |

build: 1579b0254 (12977)
wall time: 31 s

## 1.5B | CPU, 4 threads

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CPU        |       4 |           pp512 |        80.78 ± 11.01 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CPU        |       4 |           tg128 |         20.18 ± 0.15 |

build: 1579b0254 (12977)
wall time: 32 s

## 1.5B | CPU, 8 threads

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CPU        |       8 |           pp512 |         81.52 ± 7.42 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CPU        |       8 |           tg128 |         19.54 ± 1.76 |

build: 1579b0254 (12977)
wall time: 34 s

## 8B | CPU, 4 threads

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | CPU        |       4 |           pp512 |         12.44 ± 0.10 |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | CPU        |       4 |           tg128 |          4.23 ± 0.02 |

build: 1579b0254 (12977)
wall time: 207 s

## 8B | AMD GPU 14 layers (Ollama-like)

| model                          |       size |     params | backend    | ngl | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------------ | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  14 | Vulkan1      |           pp512 |         22.57 ± 0.00 |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  14 | Vulkan1      |           tg128 |          3.68 ± 0.05 |

build: 1579b0254 (12977)
wall time: 150 s

## 8B | AMD GPU 22 layers

| model                          |       size |     params | backend    | ngl | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------------ | --------------: | -------------------: |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  22 | Vulkan1      |           pp512 |         20.18 ± 4.10 |
| qwen3 8B Q4_K - Medium         |   4.86 GiB |     8.19 B | Vulkan     |  22 | Vulkan1      |           tg128 |          4.31 ± 0.61 |

build: 1579b0254 (12977)
wall time: 144 s

DONE
