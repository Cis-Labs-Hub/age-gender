
### all

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 33943 | 6.954 | 0.438 | 0.958 | 0.925 | 0.977 |
| ours-auto | 33943 | 6.931 | 0.440 | 0.958 | 0.925 | 0.978 |
| audeering-24L | 33943 | 9.676 | 0.339 | 0.698 | 0.180 | 0.961 |
| audeering-6L | 33943 | 9.321 | 0.350 | 0.695 | 0.165 | 0.967 |

### source=cv

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 32306 | 7.001 | 0.436 | 0.977 | - | 0.978 |
| ours-auto | 32306 | 6.978 | 0.438 | 0.977 | - | 0.978 |
| audeering-24L | 32306 | 9.711 | 0.337 | 0.956 | - | 0.961 |
| audeering-6L | 32306 | 9.324 | 0.350 | 0.960 | - | 0.968 |

### source=libritts_r

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 965 | - | - | 0.966 | - | 0.963 |
| ours-auto | 965 | - | - | 0.966 | - | 0.963 |
| audeering-24L | 965 | - | - | 0.961 | - | 0.958 |
| audeering-6L | 965 | - | - | 0.959 | - | 0.959 |

### source=speechocean

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 480 | 4.556 | 0.548 | 0.749 | 0.925 | 0.921 |
| ours-auto | 480 | 4.445 | 0.542 | 0.746 | 0.925 | 0.925 |
| audeering-24L | 480 | 9.765 | 0.315 | 0.649 | 0.180 | 0.914 |
| audeering-6L | 480 | 10.883 | 0.292 | 0.640 | 0.165 | 0.907 |

### source=vctk

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 192 | 5.193 | 0.490 | 0.990 | - | 0.990 |
| ours-auto | 192 | 5.292 | 0.500 | 0.990 | - | 0.990 |
| audeering-24L | 192 | 3.625 | 0.641 | 1.000 | - | 1.000 |
| audeering-6L | 192 | 4.820 | 0.516 | 0.990 | - | 1.000 |

### gender=female

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 9471 | 6.850 | 0.428 | 0.972 | - | 0.974 |
| ours-auto | 9471 | 6.792 | 0.433 | 0.972 | - | 0.975 |
| audeering-24L | 9471 | 8.085 | 0.414 | 0.964 | - | 0.982 |
| audeering-6L | 9471 | 8.799 | 0.346 | 0.954 | - | 0.965 |

### gender=male

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 22324 | 7.038 | 0.439 | 0.977 | - | 0.979 |
| ours-auto | 22324 | 7.026 | 0.440 | 0.977 | - | 0.979 |
| audeering-24L | 22324 | 10.319 | 0.310 | 0.950 | - | 0.952 |
| audeering-6L | 22324 | 9.549 | 0.351 | 0.966 | - | 0.968 |

### gender=child

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 200 | 2.252 | 0.825 | 0.925 | 0.925 | - |
| ours-auto | 200 | 2.245 | 0.815 | 0.925 | 0.925 | - |
| audeering-24L | 200 | 14.246 | 0.125 | 0.180 | 0.180 | - |
| audeering-6L | 200 | 15.052 | 0.115 | 0.165 | 0.165 | - |

### gender=unknown

| model | n | age_mae | decade_acc | gender_uar | child_recall | adult_fm_acc |
|---|---|---|---|---|---|---|
| ours | 1948 | 6.985 | 0.432 | - | - | - |
| ours-auto | 1948 | 6.989 | 0.429 | - | - | - |
| audeering-24L | 1948 | 9.407 | 0.334 | - | - | - |
| audeering-6L | 1948 | 8.606 | 0.382 | - | - | - |
