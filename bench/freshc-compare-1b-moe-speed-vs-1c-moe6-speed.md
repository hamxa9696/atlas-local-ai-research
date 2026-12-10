# Fresh-C: 1b-moe-speed vs 1c-moe6-speed

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | 1b-moe-speed | 12 | 0 | 61% | 12 | 12 | 0 | 0 | 4.8 |
| freshc1 | 1c-moe6-speed | 12 | 0 | 59% | 12 | 12 | 0 | 0 | 6.6 |
| freshc2 | 1b-moe-speed | 12 | 0 | 65% | 12 | 12 | 0 | 0 | 4.9 |
| freshc2 | 1c-moe6-speed | 12 | 0 | 60% | 12 | 12 | 0 | 0 | 4.7 |
| freshc3 | 1b-moe-speed | 12 | 0 | 63% | 10 | 10 | 2 | 0 | 4.2 |
| freshc3 | 1c-moe6-speed | 12 | 0 | 62% | 11 | 11 | 1 | 0 | 4.3 |
| **all** | 1b-moe-speed | 36 | 0 | 63% | 34 | 34 | 2 | 0 | 4.6 |
| **all** | 1c-moe6-speed | 36 | 0 | 61% | 35 | 35 | 1 | 0 | 5.2 |

## Per task (1b-moe-speed -> 1c-moe6-speed)

| task | strict | checks passed | 1c-moe6-speed says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 0/12 -> 0/12 | - |  |
| C1-02 | n -> n | 4/14 -> 1/14 | - |  |
| C1-03 | n -> n | 3/12 -> 5/12 | - |  |
| C1-04 | n -> n | 1/14 -> 0/14 | - |  |
| C1-05 | n -> n | 15/24 -> 17/24 | - |  |
| C1-06 | n -> n | 21/25 -> 21/25 | - |  |
| C1-07 | n -> n | 18/28 -> 16/28 | - |  |
| C1-08 | n -> n | 21/23 -> 20/23 | - |  |
| C1-09 | n -> n | 16/22 -> 17/22 | - |  |
| C1-10 | n -> n | 15/24 -> 14/24 | - |  |
| C1-11 | n -> n | 15/22 -> 16/22 | - |  |
| C1-12 | n -> n | 19/23 -> 17/23 | - |  |
| C2-01 | n -> n | 8/9 -> 6/9 | - |  |
| C2-02 | n -> n | 1/10 -> 2/10 | - |  |
| C2-03 | n -> n | 5/8 -> 5/8 | - |  |
| C2-04 | n -> n | 14/26 -> 14/26 | - |  |
| C2-05 | n -> n | 1/8 -> 7/10 | - |  |
| C2-06 | n -> n | 19/28 -> 11/28 | - |  |
| C2-07 | n -> n | 20/25 -> 17/25 | - |  |
| C2-08 | n -> n | 18/27 -> 15/27 | - |  |
| C2-09 | n -> n | 14/24 -> 16/24 | - |  |
| C2-10 | n -> n | 32/41 -> 32/41 | - |  |
| C2-11 | n -> n | 31/45 -> 28/45 | - |  |
| C2-12 | n -> n | 15/22 -> 13/22 | - |  |
| C3-01 | n -> n | 1/15 -> 11/15 | - |  |
| C3-02 | n -> n | 0/15 -> 1/15 | - |  |
| C3-03 | n -> n | 3/16 -> 1/16 | - |  |
| C3-04 | n -> n | 38/39 -> 34/39 | - |  |
| C3-05 | n -> n | 31/33 -> 31/33 | - |  |
| C3-06 | n -> n | 29/35 -> 24/35 | - |  |
| C3-07 | n -> n | 12/32 -> 10/32 | - |  |
| C3-08 | n -> n | 30/57 -> 29/57 | - |  |
| C3-09 | n -> n | 13/34 -> 13/34 | - |  |
| C3-10 | n -> n | 21/25 -> 23/25 | - |  |
| C3-11 | n -> n | 19/36 -> 22/36 | - |  |
| C3-12 | n -> n | 39/40 -> 35/40 | - |  |
