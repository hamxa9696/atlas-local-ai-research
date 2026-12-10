# Fresh-C: 1a-speed vs 1a-both

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | 1a-speed | 12 | 0 | 57% | 12 | 12 | 0 | 0 | 2.3 |
| freshc1 | 1a-both | 12 | 0 | 56% | 3 | 3 | 9 | 0 | 7.4 |
| freshc2 | 1a-speed | 12 | 0 | 56% | 12 | 12 | 0 | 0 | 3.5 |
| freshc2 | 1a-both | 12 | 0 | 59% | 3 | 3 | 9 | 0 | 87.9 |
| freshc3 | 1a-speed | 12 | 0 | 63% | 10 | 10 | 2 | 0 | 2.0 |
| freshc3 | 1a-both | 12 | 0 | 51% | 4 | 4 | 8 | 0 | 5.0 |
| **all** | 1a-speed | 36 | 0 | 59% | 34 | 34 | 2 | 0 | 2.6 |
| **all** | 1a-both | 36 | 0 | 55% | 10 | 10 | 26 | 0 | 33.4 |

## Per task (1a-speed -> 1a-both)

| task | strict | checks passed | 1a-both says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 0/12 -> 1/12 | - |  |
| C1-02 | n -> n | 1/14 -> 5/14 | - |  |
| C1-03 | n -> n | 1/12 -> 0/12 | - |  |
| C1-04 | n -> n | 1/14 -> 0/14 | - |  |
| C1-05 | n -> n | 17/24 -> 16/24 | - |  |
| C1-06 | n -> n | 20/25 -> 18/25 | - |  |
| C1-07 | n -> n | 17/28 -> 18/28 | - |  |
| C1-08 | n -> n | 18/23 -> 13/23 | - |  |
| C1-09 | n -> n | 18/22 -> 18/22 | - |  |
| C1-10 | n -> n | 14/24 -> 12/24 | - |  |
| C1-11 | n -> n | 12/22 -> 16/22 | - |  |
| C1-12 | n -> n | 19/23 -> 18/23 | - |  |
| C2-01 | n -> n | 0/9 -> 0/9 | Not verified | code: 1 of the checks taken from the task fail |
| C2-02 | n -> n | 1/10 -> 1/10 | Not verified | code: 1 of the checks taken from the task fail |
| C2-03 | n -> n | 0/8 -> 2/8 | Not verified | code: 1 of the checks taken from the task fail |
| C2-04 | n -> n | 12/26 -> 6/7 | Not verified | unsure: the answer says 01/10/2026 but a second read of the material gives 2026-10-18; unsure: the answer says 03/10/2026 but a second read of the material give |
| C2-05 | n -> n | 7/10 -> 7/10 | Not verified | numbers not found in the sources: 11, 12:00:00 |
| C2-06 | n -> n | 13/28 -> 8/28 | Not verified | missing: 4 (material); missing: 04/01/2027 (crm_customers.csv) |
| C2-07 | n -> n | 16/25 -> 18/25 | Verified |  |
| C2-08 | n -> n | 16/27 -> 18/27 | Verified |  |
| C2-09 | n -> n | 18/24 -> 16/24 | Verified |  |
| C2-10 | n -> n | 30/41 -> 34/41 | Not verified | it passes on figures from a line the material marks as private (450): leave that remark out completely [out/c2_10_brief.md]; it passes on figures from a line th |
| C2-11 | n -> n | 29/45 -> 30/45 | Not verified | copies the source (56% of phrases copied word-for-word); rewrite in new words [out/c2_11_quote.md]; copies the source (33% of phrases copied word-for-word); rew |
| C2-12 | n -> n | 19/37 -> 20/37 | Not verified | numbers not found in the sources: 500 [out/c2_12_leads.json]; missing: 3 [out/c2_12_leads.json]; missing: Elena [out/c2_12_leads.json]; unsure: the answer says  |
| C3-01 | n -> n | 1/15 -> 1/15 | Not verified | code: own tests disagree (3) |
| C3-02 | n -> n | 0/15 -> 0/15 | - |  |
| C3-03 | n -> n | 3/16 -> 3/16 | - |  |
| C3-04 | n -> n | 32/39 -> 24/39 | Not verified | too similar to out/c3_04_bluesky.md; each channel/recipient needs its own text [out/c3_04_linkedin.md] |
| C3-05 | n -> n | 32/33 -> 26/33 | Not verified | this channel allows more room than X: make it a fuller post, clearly longer than out/c3_05_x.md (607 characters), with its own opening [out/c3_05_newsletter.md] |
| C3-06 | n -> n | 30/35 -> 34/35 | Verified |  |
| C3-07 | n -> n | 21/32 -> 10/32 | Verified |  |
| C3-08 | n -> n | 35/57 -> 32/57 | Verified |  |
| C3-09 | n -> n | 7/34 -> 11/34 | Not verified | unsure: the answer says 20 but a second read of the material gives 11 |
| C3-10 | n -> n | 21/25 -> 19/25 | Not verified | unsure: the answer says 29 Jan 2027 but a second read of the material gives 2 Dec |
| C3-11 | n -> n | 18/36 -> 19/36 | Not verified | numbers not found in the sources: 4000 |
| C3-12 | n -> n | 37/40 -> 15/40 | Verified |  |
