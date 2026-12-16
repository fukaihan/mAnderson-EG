# Modified Anderson-Accelerated Extra-Gradient Algorithm

Python code for the experiments in section4 of *Modified Anderson-accelerated extragradient algorithm for pseudo-monotone variational inequalities* by K. Fu, H. Li, X. Qu and Y. Xiao.

## Files

- `src/Effective_Anderson.py`: Figure1 in Section4.1, records the effective Anderson step of Algorithm1 solving linear equations.
- `src/Example4.1.py`: Figure2 and Figure3, comparision of six algorithms and performance of memory of history depth of Algorithm1 in Example 4.1.
- `src/Example4.2.py`: Figure4 and Figure5, comparision of six algorithms and performance of memory of history depth of Algorithm1 in Example 4.2.
- `src/Example4_Tikhonov.py`: Figure6 and Figure7 in Section4.3.

## Note

The table data in the paper are averaged over 50 independent runs, each with a different random seed. Parameters were tuned following the paper; the detailed settings are shown below.

## Run

### Effective_Anderson_step.py

|Line| Parameter | Value |
| --- | --- | --- |
| 10 | Dimension $n$ | 5 |
| `x0` | `(1.3, 0.2)` | --- |
| `tau` | `7e-4` | --- |
| Anderson depth | `m = 1` | --- |
| Safeguard | `nu = 0.01`, `rho = 0.999` | --- |

### Example4.1.py

### Example4.2.py

### Example4_Tikhonov.py

