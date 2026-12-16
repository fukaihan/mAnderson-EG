# Modified Anderson-Accelerated Extra-Gradient Algorithm

Python code for the experiments in section4 of *Modified Anderson-accelerated extragradient algorithm for pseudo-monotone variational inequalities* by K. Fu, H. Li, X. Qu and Y. Xiao.

## Files

- `Effective_Anderson.py`: Figure1 in Section4.1, records the effective Anderson step of Algorithm1 solving linear equations.
- `Example4.1.py`: Figure2 and Figure3, comparision of six algorithms and performance of memory of history depth of Algorithm1 in Example 4.1.
- `Example4.2.py`: Figure4 and Figure5, comparision of six algorithms and performance of memory of history depth of Algorithm1 in Example 4.2.
- `Example4_Tikhonov.py`: Figure6 and Figure7 in Section4.3.

## Note

**The table data in the paper are averaged over 50 independent runs, each with a different random seed. Parameters were tuned following the paper; the detailed settings are shown below. Thus should change the random seed in each experiment**

## Run

### Effective_Anderson_step.py

|Line| Parameter | Value |
| --- | --- | --- |
| 10 | $n=2D$ | $D=5$ |
| 11 | Random seed | 306 |
| 16 | $M$ | 5000 |

### Example4.1.py

In line 1195, set figure_type="single" for Figure2 and figure_type="multi" for Figure3.

- `figure_type="single"`: change the parameters of Algorithm1 in line 1199-1204. change the paramenters of EG-Anderson(1) in line 806-814. change the parameters of Wang Alg3.1 in line 849-856. change the parameters of Peng Alg1 in line 863-870. change the parameters of Xie Alg3 in line 919-927.
- `figure_type="multi"`: change the parameters of Algorithm1 in line 1208-1213.

### Example4.2.py

In line 1281, set figure_type="single" for Figure4 and figure_type="multi" for Figure5.

- `figure_type="single"`: change the parameters of Algorithm1 in line 1285-1289. change the paramenters of EG-Anderson(1) in line 877-885. change the parameters of Wang Alg3.1 in line 893-900. change the parameters of Peng Alg1 in line 925-932. change the parameters of Xie Alg3 in line 940-948.
- `figure_type="multi"`: change the parameters of Algorithm1 in line 1293-1297.

### Example4_Tikhonov.py

change the parameters of problem and algorithms from line 1111-1135.

For Figures 6 and 7, set num_iterations = 40. For Table 3, increase num_iterations to 10000 and perform 50 independent runs with different random seeds.
