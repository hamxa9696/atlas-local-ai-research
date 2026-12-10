# Fresh-C: 1a-speed vs 1b-moe-speed

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | 1a-speed | 12 | 0 | 57% | 12 | 12 | 0 | 0 | 2.3 |
| freshc1 | 1b-moe-speed | 12 | 0 | 61% | 12 | 12 | 0 | 0 | 4.8 |
| freshc2 | 1a-speed | 12 | 0 | 56% | 12 | 12 | 0 | 0 | 3.5 |
| freshc2 | 1b-moe-speed | 12 | 0 | 65% | 12 | 12 | 0 | 0 | 4.9 |
| freshc3 | 1a-speed | 12 | 0 | 63% | 10 | 10 | 2 | 0 | 2.0 |
| freshc3 | 1b-moe-speed | 12 | 0 | 63% | 10 | 10 | 2 | 0 | 4.2 |
| **all** | 1a-speed | 36 | 0 | 59% | 34 | 34 | 2 | 0 | 2.6 |
| **all** | 1b-moe-speed | 36 | 0 | 63% | 34 | 34 | 2 | 0 | 4.6 |

## Per task (1a-speed -> 1b-moe-speed)

| task | strict | checks passed | 1b-moe-speed says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 0/12 -> 0/12 | - |  |
| C1-02 | n -> n | 1/14 -> 4/14 | - |  |
| C1-03 | n -> n | 1/12 -> 3/12 | - |  |
| C1-04 | n -> n | 1/14 -> 1/14 | - |  |
| C1-05 | n -> n | 17/24 -> 15/24 | - |  |
| C1-06 | n -> n | 20/25 -> 21/25 | - |  |
| C1-07 | n -> n | 17/28 -> 18/28 | - |  |
| C1-08 | n -> n | 18/23 -> 21/23 | - |  |
| C1-09 | n -> n | 18/22 -> 16/22 | - |  |
| C1-10 | n -> n | 14/24 -> 15/24 | - |  |
| C1-11 | n -> n | 12/22 -> 15/22 | - |  |
| C1-12 | n -> n | 19/23 -> 19/23 | - |  |
| C2-01 | n -> n | 0/9 -> 8/9 | - |  |
| C2-02 | n -> n | 1/10 -> 1/10 | - |  |
| C2-03 | n -> n | 0/8 -> 5/8 | - |  |
| C2-04 | n -> n | 12/26 -> 14/26 | - |  |
| C2-05 | n -> n | 7/10 -> 1/8 | - |  |
| C2-06 | n -> n | 13/28 -> 19/28 | - |  |
| C2-07 | n -> n | 16/25 -> 20/25 | - |  |
| C2-08 | n -> n | 16/27 -> 18/27 | - |  |
| C2-09 | n -> n | 18/24 -> 14/24 | - |  |
| C2-10 | n -> n | 30/41 -> 32/41 | - |  |
| C2-11 | n -> n | 29/45 -> 31/45 | - |  |
| C2-12 | n -> n | 19/37 -> 15/22 | - |  |
| C3-01 | n -> n | 1/15 -> 1/15 | - |  |
| C3-02 | n -> n | 0/15 -> 0/15 | - |  |
| C3-03 | n -> n | 3/16 -> 3/16 | - |  |
| C3-04 | n -> n | 32/39 -> 38/39 | - |  |
| C3-05 | n -> n | 32/33 -> 31/33 | - |  |
| C3-06 | n -> n | 30/35 -> 29/35 | - |  |
| C3-07 | n -> n | 21/32 -> 12/32 | - |  |
| C3-08 | n -> n | 35/57 -> 30/57 | - |  |
| C3-09 | n -> n | 7/34 -> 13/34 | - |  |
| C3-10 | n -> n | 21/25 -> 21/25 | - |  |
| C3-11 | n -> n | 18/36 -> 19/36 | - |  |
| C3-12 | n -> n | 37/40 -> 39/40 | - |  |
