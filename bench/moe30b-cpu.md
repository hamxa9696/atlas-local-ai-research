| model                          |       size |     params | backend    | threads |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --: | --------------: | -------------------: |
| qwen3moe 30B.A3B Q4_K - Medium |  17.28 GiB |    30.53 B | CPU        |       4 |   1 |           pp128 |          4.76 ± 0.88 |
| qwen3moe 30B.A3B Q4_K - Medium |  17.28 GiB |    30.53 B | CPU        |       4 |   1 |            tg64 |          2.78 ± 1.73 |
| qwen3moe 30B.A3B Q4_K - Medium |  17.28 GiB |    30.53 B | CPU        |       8 |   1 |            tg64 |          2.14 ± 0.74 |
| qwen3moe 30B.A3B Q4_K - Medium |  17.28 GiB |    30.53 B | Vulkan     |   8 |   1 | Vulkan1      |    1 |           pp128 |         11.07 ± 0.30 |
| qwen3moe 30B.A3B Q4_K - Medium |  17.28 GiB |    30.53 B | Vulkan     |   8 |   1 | Vulkan1      |    1 |           tg128 |          5.02 ± 0.20 |
ggml_vulkan: Device memory allocation of size 920438784 failed.
ggml_backend_buft_alloc_buffer_n_default: failed to allocate Vulkan1 buffer of size 920438784
llama_model_load: error loading model: unable to allocate Vulkan1 buffer
llama_model_load_from_file_impl: failed to load model
llama_bench: error: failed to load model 'models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf'
