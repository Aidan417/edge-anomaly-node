# Raw data

Download the ten CWRU drive-end recordings (0 HP, ~1797 rpm) into this folder.
They are not committed to git.

```
for f in 97 105 169 209 118 185 222 130 197 234; do
  curl -O https://engineering.case.edu/sites/default/files/$f.mat
done
```

| File | Condition |
| --- | --- |
| 97.mat | healthy baseline (recorded at 48 kHz) |
| 105 / 169 / 209 | inner-race fault, 0.007 / 0.014 / 0.021 in |
| 118 / 185 / 222 | ball fault, 0.007 / 0.014 / 0.021 in |
| 130 / 197 / 234 | outer-race fault, 0.007 / 0.014 / 0.021 in |

Source: Case Western Reserve University Bearing Data Center.
