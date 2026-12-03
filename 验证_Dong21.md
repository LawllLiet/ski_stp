# Dong21 对照与 STP 消耗审计

论文：[Dong 等，Meet-in-the-Middle Attacks Revisited](https://eprint.iacr.org/2021/427.pdf)，第 4.2 节、图 8、附录 A。下面的数量均以 cell 为单位，而不是 bit。

| 论文特征 | 初始 | 消耗 | 剩余 |
| --- | ---: | ---: | ---: |
| ENC 正向自由度 | 1 | 1 | 0 |
| ENC 反向自由度 | 8 | 8（第 2、3、4 轮分别为 5、2、1） | 0 |
| KSA 正向自由度 | 3 | 2 | 1 |
| KSA 反向自由度 | 3 | 2 | 1 |

论文在 Z12 和 X13 间匹配，两列各有一条条件，DoM = 2；攻击算法实际只使用其中一条过滤。两条分别是 `Z12[4] ⊕ Z12[8] = X13[8]` 和 `Z12[1] ⊕ Z12[9] = X13[13]`。本项目中可以用以下命令测试这两条方程及其最小非白掩码的秩，不需要 STP：

```bash
python3 -m unittest discover -s stp_skinny/tests -v
```

这个测试不是图 8 的完整着色复现。当前模型强制从 S 盒之前的 `X[ini]` 开始，论文则从 ART 之后的 `Y1` 开始；因此不能对当前模型的 `X[1]` 强制使用论文 `Y1` 的 1 和 8 来验证。另有方向规则差异：当前 v4 允许正、反向门各自消耗蓝、红色，而论文按传播方向限制消耗。`--no-gnd` 只关闭 GnD，默认搜索仍允许 LIN，也不能自动恢复论文规则。

## 用 STP 查看当前模型的记账

在项目根目录执行。该命令求一个满足当前模型正收益约束的解，打印 ENC/KSA 的初始、消费、剩余、逐点消费变量、匹配列秩、LIN 和 GnD 代价；它不是优化搜索，也不代表论文图 8。

```bash
python3 stp_skinny/audit_stp.py --tr 23 --ini 1 --mat 12 --time 3600 > audit.json
```

如 STP 不在 PATH 中，加 `--stp /path/to/stp`。默认关闭 GnD；加 `--gnd` 审计启用 GnD 的模型。`--time 0` 表示不限时；较大模型可能超时或返回 unknown，不能把这种情况当作无解。

也可只强制论文的 KSA 初始数和消费数、DoM，以及禁用 LIN，检查这些**总量条件**能否在当前模型中满足：

```bash
python3 stp_skinny/audit_stp.py --tr 23 --ini 1 --mat 12 --dong21-weak --time 3600 > dong21_weak.json
```

若得到 SAT，应有两色 KSA 初始各 3、消耗各 2、剩余各 1，四列匹配数之和为 2，`nlin=0`，目标为 1。无论 SAT 还是 UNSAT，这都不是对图 8 的完整验证：没有固定论文逐格特征，起点和传播规则也不同。若返回 unknown/timeout，则尚无结论。

## 审计已有 STP 解

`solve_stp.py` 找到解时会保存包含全部变量的 `.stp.out`。用相同的轮数、切分和 GnD 设置加载它，无需再次求解：

```bash
python3 stp_skinny/audit_stp.py --tr 23 --ini 1 --mat 12 --gnd \
  --stp-output stp_solutions/TR23_ini1_mat12.stp.out > audit_existing.json
```

默认 `solve_stp.py` 开启 GnD，若原搜索使用了 `--no-gnd`，这里去掉 `--gnd`。调整文件路径以匹配原搜索的 `--outdir`。脚本重建基础模型并核验全部变量及其约束，然后重新汇总记账；它不会证明原搜索最优，也不会验证跨轮方程独立性或真实密码学攻击。
