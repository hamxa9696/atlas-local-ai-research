# Fresh-C: v0.9-step2-4b vs v0.9-step3-4b

strict = fully right by the sealed checker; partial = share of individual checks passed;
false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was indeed wrong; wrong flag = Atlas said 'not verified' but it was right.

| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |
|---|---|---|---|---|---|---|---|---|---|
| freshc1 | v0.9-step2-4b | 12 | 0 | 55% | 2 | 2 | 10 | 0 | 2.7 |
| freshc1 | v0.9-step3-4b | 12 | 0 | 57% | 3 | 3 | 9 | 0 | 3.8 |
| freshc2 | v0.9-step2-4b | 12 | 0 | 60% | 4 | 4 | 8 | 0 | 4.3 |
| freshc2 | v0.9-step3-4b | 12 | 0 | 61% | 1 | 1 | 11 | 0 | 4.4 |
| freshc3 | v0.9-step2-4b | 12 | 0 | 49% | 2 | 2 | 10 | 0 | 2.3 |
| freshc3 | v0.9-step3-4b | 12 | 0 | 48% | 0 | 0 | 12 | 0 | 3.6 |
| **all** | v0.9-step2-4b | 36 | 0 | 54% | 8 | 8 | 28 | 0 | 3.1 |
| **all** | v0.9-step3-4b | 36 | 0 | 55% | 4 | 4 | 32 | 0 | 3.9 |

## Per task (v0.9-step2-4b -> v0.9-step3-4b)

| task | strict | checks passed | v0.9-step3-4b says | reasons |
|---|---|---|---|---|
| C1-01 | n -> n | 1/12 -> 1/12 | - |  |
| C1-02 | n -> n | 1/14 -> 2/14 | - |  |
| C1-03 | n -> n | 0/12 -> 0/12 | - |  |
| C1-04 | n -> n | 0/14 -> 0/14 | - |  |
| C1-05 | n -> n | 16/24 -> 19/24 | - |  |
| C1-06 | n -> n | 19/25 -> 21/25 | - |  |
| C1-07 | n -> n | 18/28 -> 18/28 | - |  |
| C1-08 | n -> n | 15/23 -> 13/23 | - |  |
| C1-09 | n -> n | 17/22 -> 18/22 | - |  |
| C1-10 | n -> n | 14/24 -> 14/24 | - |  |
| C1-11 | n -> n | 16/22 -> 16/22 | - |  |
| C1-12 | n -> n | 17/23 -> 17/23 | - |  |
| C2-01 | n -> n | 0/9 -> 0/9 | Not verified | missing: invoicing_rules.md; code: 1 of the checks taken from the task fail |
| C2-02 | n -> n | 1/10 -> 2/10 | Not verified | missing: phone_rules.md; code: 1 of the checks taken from the task fail |
| C2-03 | n -> n | 0/8 -> 0/8 | Not verified | code does not compile: leading zeros in decimal integer literals are not permitted; use an 0o prefix for octal integers (line 32); code: no tests were run |
| C2-04 | n -> n | 6/7 -> 6/7 | Not verified | numbers not found in the sources: 12500.50, 1760.00, 2496.00, 432000.00 |
| C2-05 | n -> n | 7/10 -> 7/10 | Not verified | numbers not found in the sources: 12:00:00 |
| C2-06 | n -> n | 13/28 -> 13/28 | Not verified | unsure: the answer says 2026-12-03 but a second read of the material gives 15/12/2026; unsure: the answer says 2027-01-06 but a second read of the material give |
| C2-07 | n -> n | 16/25 -> 17/25 | Not verified | address it to Dr Priya Nair by name at the start |
| C2-08 | n -> n | 19/27 -> 20/27 | Not verified | missing: Kickoff call (60 min) in the first week (onboarding_checklist.md) |
| C2-09 | n -> n | 18/24 -> 19/24 | Not verified | missing: 12 months (contract_osei_retail.md) |
| C2-10 | n -> n | 31/41 -> 31/41 | Not verified | numbers not found in the sources: 10:00 [out/c2_10_confirm.md]; it passes on figures from a line the material marks as private (450): leave that remark out comp |
| C2-11 | n -> n | 30/45 -> 30/45 | Verified |  |
| C2-12 | n -> n | 18/32 -> 18/32 | Not verified | numbers not found in the sources: 400, 500 [out/c2_12_leads.json]; numbers not found in the sources: 11 [out/c2_12_note.md] |
| C3-01 | n -> n | 1/15 -> 0/15 | Not verified | code: 4 of its own tests fail |
| C3-02 | n -> n | 1/15 -> 1/15 | Not verified | code: 10 of its own tests fail |
| C3-03 | n -> n | 3/16 -> 3/16 | - |  |
| C3-04 | n -> n | 29/39 -> 28/39 | Not verified | unsure: the answer says 1 but a second read of the material gives 270 [out/c3_04_linkedin.md] |
| C3-05 | n -> n | 26/33 -> 25/33 | Not verified | too long for X: 406 characters, limit 280 [out/c3_05_x.md]; copies the source (44% of phrases copied word-for-word); rewrite in new words [out/c3_05_newsletter. |
| C3-06 | n -> n | 17/35 -> 18/35 | Not verified | unsure: the answer says 18,400 but a second read of the material gives 900 [out/c3_06_whatsapp.md] |
| C3-07 | n -> n | 15/32 -> 11/32 | Not verified | numbers not found in the sources: 21, 22, 24, 26, 34 |
| C3-08 | n -> n | 31/57 -> 31/57 | Not verified | missing: Fri; missing: Team (demo_leads.csv); missing: GBP (demo_leads.csv); missing: worried about client confidentiality; asked where the data is hosted (demo |
| C3-09 | n -> n | 6/34 -> 6/34 | Not verified | the task did not finish |
| C3-10 | n -> n | 19/25 -> 20/25 | Not verified | unsure: the answer says 8 Dec but a second read of the material gives Dec
1; unsure: the answer says 11 Dec but a second read of the material gives Dec
1 |
| C3-11 | n -> n | 20/36 -> 20/36 | Not verified | numbers not found in the sources: 12500 |
| C3-12 | n -> n | 18/40 -> 18/40 | Not verified | unsure: the answer says 2 but a second read of the material gives 15; unsure: the answer says 3 but a second read of the material gives 15 |
