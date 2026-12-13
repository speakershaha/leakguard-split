# Split audit · FAIL

4 train · 2 validation · 6 of 6 checks run · exit 1

| Check | Result | Findings |
|:---|:---|:---|
| Rows | **PASS** | 0 indices on both sides |
| Groups | **FAIL** | 1 shared groups, 1 validation rows affected · Row IDs: 4 |
| Time | **FAIL** | 2 train windows violate gap 3 input units, 1 start at/after validation · Row IDs: 2, 3 |
| Space | **FAIL** | 2 train rows inside 0.5 km, nearest 0 km · Row IDs: 1, 2 |
| Duplicates | **FAIL** | 1 matching pairs (cosine, cutoff 0.999) · Train → validation: 1 → 4 |
| Class balance | **WARN** | Total variation 75.00%, limit 10.00% |

PASS covers only checks run. SKIP means untested. Inspect approximate matches before excluding data. Row IDs are zero-based.
