llama-bench.exe : load_backend: loaded RPC backend from C:\Users\user\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\s
cratch-workspaces\0523df51-fc0d-4fbb-9b0a-7118d41f1d53\127b5437-3f3f-4761-af2a-266532c617c9\scratch-2026-12-04-c4f364\e
ngine\vulkan\ggml-rpc.dll
At line:1 char:514
+ ... tion $root; & "$root\engine\vulkan\llama-bench.exe" -m "$root\models\ ...
+                 ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : NotSpecified: (load_backend: l...an\ggml-rpc.dll:String) [], RemoteException
    + FullyQualifiedErrorId : NativeCommandError
 
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = Intel(R) UHD Graphics 620 (Intel Corporation) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | fp4: 0 | warp 
size: 32 | shared memory: 32768 | int dot: 0 | matrix cores: none
ggml_vulkan: 1 = AMD Radeon Pro WX3200 Graphics (AMD proprietary driver) | uma: 0 | rebar: 0 | fp16: 0 | bf16: 0 | 
fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 0 | matrix cores: none
load_backend: loaded Vulkan backend from C:\Users\user\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\scratch-workspac
es\0523df51-fc0d-4fbb-9b0a-7118d41f1d53\127b5437-3f3f-4761-af2a-266532c617c9\scratch-2026-12-04-c4f364\engine\vulkan\gg
ml-vulkan.dll
load_backend: loaded CPU backend from C:\Users\user\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\scratch-workspaces\
0523df51-fc0d-4fbb-9b0a-7118d41f1d53\127b5437-3f3f-4761-af2a-266532c617c9\scratch-2026-12-04-c4f364\engine\vulkan\ggml-
cpu-haswell.dll
| model                          |       size |     params | backend    | ngl | threads | type_k | type_v |  fa | dev          | nopo |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ------: | -----: | -----: | --: | ------------ | ---: | --------------: | -------------------: |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         45.95 ± 0.00 |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  99 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |            tg64 |          8.66 ± 0.00 |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  30 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |           pp512 |         44.70 ± 0.00 |
| qwen3 4B Q4_K - Medium         |   2.32 GiB |     4.02 B | Vulkan     |  30 |       8 |   q8_0 |   q8_0 |   1 | Vulkan1      |    1 |            tg64 |          9.23 ± 0.00 |

build: 1579b0254 (12977)
