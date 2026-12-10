# Fresh-C: v0.9-step3-4b vs v0.9-step4-4b

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | v0.9-step3-4b | 12 | 0 | 57% | 3 | 3 | 9 | 0 | 3.8 |
| freshc1 | v0.9-step4-4b | 12 | 0 | 54% | 2 | 2 | 10 | 0 | 2.9 |
| freshc2 | v0.9-step3-4b | 12 | 0 | 61% | 1 | 1 | 11 | 0 | 4.4 |
| freshc2 | v0.9-step4-4b | 12 | 0 | 56% | 2 | 2 | 10 | 0 | 4.8 |
| freshc3 | v0.9-step3-4b | 12 | 0 | 48% | 0 | 0 | 12 | 0 | 3.6 |
| freshc3 | v0.9-step4-4b | 12 | 0 | 44% | 3 | 3 | 9 | 0 | 2.5 |
| **all** | v0.9-step3-4b | 36 | 0 | 55% | 4 | 4 | 32 | 0 | 3.9 |
| **all** | v0.9-step4-4b | 36 | 0 | 50% | 7 | 7 | 29 | 0 | 3.4 |

## Per task (v0.9-step3-4b -> v0.9-step4-4b)

| task | strict | checks passed | v0.9-step4-4b says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 1/12 -> 0/12 | - |  |
| C1-02 | n -> n | 2/14 -> 1/14 | - |  |
| C1-03 | n -> n | 0/12 -> 2/12 | - |  |
| C1-04 | n -> n | 0/14 -> 0/14 | - |  |
| C1-05 | n -> n | 19/24 -> 16/24 | - |  |
| C1-06 | n -> n | 21/25 -> 17/25 | - |  |
| C1-07 | n -> n | 18/28 -> 18/28 | - |  |
| C1-08 | n -> n | 13/23 -> 14/23 | - |  |
| C1-09 | n -> n | 18/22 -> 18/22 | - |  |
| C1-10 | n -> n | 14/24 -> 15/24 | - |  |
| C1-11 | n -> n | 16/22 -> 15/22 | - |  |
| C1-12 | n -> n | 17/23 -> 16/23 | - |  |
| C2-01 | n -> n | 0/9 -> 0/9 | Not verified | code: 1 of the checks taken from the task fail |
| C2-02 | n -> n | 2/10 -> 0/10 | Not verified | code does not compile: expected ':' (line 98); missing: phone_rules.md; code: no tests were run |
| C2-03 | n -> n | 0/8 -> 0/8 | Not verified | code: 1 of the checks taken from the task fail |
| C2-04 | n -> n | 6/7 -> 6/7 | Verified |  |
| C2-05 | n -> n | 7/10 -> 7/10 | Not verified | numbers not found in the sources: 12:00:00 |
| C2-06 | n -> n | 13/28 -> 9/28 | Verified |  |
| C2-07 | n -> n | 17/25 -> 14/25 | Not verified | unsure: the answer says 11 Dec 2026 but a second read of the material gives 2026-11-02; unsure: the answer says 5 Dec 2026 but a second read of the material giv |
| C2-08 | n -> n | 20/27 -> 17/27 | Not verified | unsure: the answer says 14 but a second read of the material gives 7; unsure: the answer says 10435 but a second read of the material gives 7 |
| C2-09 | n -> n | 19/24 -> 15/24 | Not verified | unsure: the answer says GBP 9,600.00 but a second read of the material gives GBP 41.60; unsure: the answer says 5 but a second read of the material gives 1.04 |
| C2-10 | n -> n | 31/41 -> 28/41 | Not verified | missing: Elena [out/c2_10_brief.md]; start with a 'Subject:' line [out/c2_10_confirm.md]; it passes on figures from a line the material marks as private (450):  |
| C2-11 | n -> n | 30/45 -> 36/45 | Not verified | copies the source (54% of phrases copied word-for-word); rewrite in new words [out/c2_11_tasks.md]; too similar to out/c2_11_quote.md; each channel/recipient ne |
| C2-12 | n -> n | 18/32 -> 18/32 | Not verified | numbers not found in the sources: 400, 600 [out/c2_12_leads.json]; missing: 3 [out/c2_12_leads.json]; missing: Elena [out/c2_12_leads.json]; numbers not found i |
| C3-01 | n -> n | 0/15 -> 0/15 | Not verified | code: 4 of its own tests fail |
| C3-02 | n -> n | 1/15 -> 0/15 | - |  |
| C3-03 | n -> n | 3/16 -> 3/16 | - |  |
| C3-04 | n -> n | 28/39 -> 24/39 | Not verified | numbers not found in the sources: 4000 [out/c3_04_bluesky.md]; too similar to out/c3_04_bluesky.md; each channel/recipient needs its own text [out/c3_04_linkedi |
| C3-05 | n -> n | 25/33 -> 25/33 | Not verified | too long for X: 346 characters, limit 280 [out/c3_05_x.md]; copies the source (45% of phrases copied word-for-word); rewrite in new words [out/c3_05_newsletter. |
| C3-06 | n -> n | 18/35 -> 27/35 | Not verified | copies the source (43% of phrases copied word-for-word); rewrite in new words [out/c3_06_linkedin.md]; unsure: the answer says 45 but a second read of the mater |
| C3-07 | n -> n | 11/32 -> 11/32 | Not verified | copies the source (40% of phrases copied word-for-word); rewrite in new words |
| C3-08 | n -> n | 31/57 -> 15/57 | Verified |  |
| C3-09 | n -> n | 6/34 -> 6/34 | Not verified | the task did not finish |
| C3-10 | n -> n | 20/25 -> 12/25 | Verified |  |
| C3-11 | n -> n | 20/36 -> 14/36 | Not verified | numbers not found in the sources: 4000 |
| C3-12 | n -> n | 18/40 -> 27/40 | Verified |  |
