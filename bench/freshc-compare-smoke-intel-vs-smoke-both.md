# Fresh-C: smoke-intel vs smoke-both

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | smoke-intel | 2 | 0 | 4% | 0 | 0 | 2 | 0 | 8.8 |
| freshc1 | smoke-both | 2 | 0 | 23% | 0 | 0 | 2 | 0 | 3.9 |
| **all** | smoke-intel | 2 | 0 | 4% | 0 | 0 | 2 | 0 | 8.8 |
| **all** | smoke-both | 2 | 0 | 23% | 0 | 0 | 2 | 0 | 3.9 |

## Per task (smoke-intel -> smoke-both)

| task | strict | checks passed | smoke-both says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 1/12 -> 1/12 | - |  |
| C1-02 | n -> n | 0/14 -> 5/14 | - |  |
