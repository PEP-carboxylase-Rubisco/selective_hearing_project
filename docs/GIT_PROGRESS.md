# Git 进展记录

本文档记录 `selective_hearing_project` 从初始化到当前 `main` 分支的每次提交，并说明每次提交对研究流程的作用。

更新时间：2026-11-27  
当前分支：`main`  
当前最新提交：`c8a8e6c`

## 提交时间线

| 顺序 | 提交 | 提交信息 | 作用与进展 |
|---:|---|---|---|
| 1 | `284ab2c` | Initial commit | 创建项目仓库和最初 README。 |
| 2 | `547d35c` | Add files via upload | 加入 Look Once to Hear 的源码、配置、数据说明、模型、损失函数和训练器。项目开始具备目标说话人提取的代码基础。 |
| 3 | `b5c9af6` | Add files via upload | 将双人混合和人物频道控制脚本加入仓库根目录。 |
| 4 | `8ef8285` | Add files via upload | 将双人混合和频道控制脚本整理到 `src/` 目录。 |
| 5 | `c82e82f` | Delete 04_make_mixture.py | 删除根目录中重复的双人混合脚本。 |
| 6 | `9e0a170` | Delete 05_channel_mix.py | 删除根目录中重复的频道控制脚本。 |
| 7 | `59ddf25` | 完善项目 README 与研究路线 | 将项目目标明确为选择性听觉、说话人频道控制和普通话语音掩蔽，并写出分阶段路线。 |
| 8 | `e60a8ef` | 添加普通话语音数据下载脚本 | 增加 AISHELL-1 普通话数据下载入口。 |
| 9 | `c826daa` | 添加普通话数据说明 | 增加 `data/README.md`，说明普通话数据的下载和本地保存方式。 |
| 10 | `44eca99` | 忽略本地音频和运行结果 | 将本地音频、运行结果、虚拟环境和缓存加入 `.gitignore`。 |
| 11 | `bad03fb` | Update README.md | 调整 README 中的项目说明和研究路线。 |
| 12 | `75ff566` | Update README.md | 修正 README 中的项目表述。 |
| 13 | `05b7fe0` | Update README.md | 继续修正 README 内容。 |
| 14 | `93f1628` | Update README.md | 调整 README 的研究说明。 |
| 15 | `d287190` | Add files via upload | 加入 AISHELL 的 `lexicon.txt` 和 `speaker.info` 资源。 |
| 16 | `0a72114` | Update README.md | 删除或调整 README 中过时的内容。 |
| 17 | `5446f34` | 添加 THCHS-30 官方语音下载脚本 | 增加 THCHS-30 普通话数据下载入口。 |
| 18 | `7cc7b24` | 添加本地语音索引脚本 | 增加 `src/06_build_audio_manifest.py`，扫描本地 WAV 并生成音频索引。 |
| 19 | `ac0f186` | 建立 MATLAB 语音掩蔽模型 | 创建 MATLAB 掩蔽实验入口，开始建立数学建模部分。 |
| 20 | `daf737a` | 添加 MATLAB 掩蔽模型说明 | 增加 `matlab/README.md`，说明如何运行 MATLAB 实验。 |
| 21 | `53a4301` | Make Mandarin subset download reproducible | 重构 AISHELL 子集下载脚本，使说话人数、语音数量和时长可控，并生成 manifest。 |
| 22 | `141a437` | Add toolbox-free Mandarin prosody estimation | 增加不依赖 Audio Toolbox 的 F0、能量、周期性和频谱质心估计。 |
| 23 | `e5f59a3` | Add Mandarin phonetic masker synthesis | 增加普通话语音型掩蔽声合成，包括 F0 变换、能量包络、谐波和元音样共振结构。 |
| 24 | `6b7f7c5` | Add Mandarin phonetic masking experiment entry point | 增加普通话掩蔽实验主入口，测试三种掩蔽模式和多个 SNR 条件。 |
| 25 | `0faf06d` | Route masking experiment to Mandarin phonetic model | 让旧的 `run_masking_experiment.m` 入口转向普通话韵律掩蔽模型。 |
| 26 | `8508a88` | Add Mandarin dataset download dependencies | 增加 `requirements-data.txt`，记录数据下载所需依赖。 |
| 27 | `c7b78ed` | Index Mandarin tone inventory from AISHELL lexicon | 增加普通话声调词典统计脚本，输出音节与声调出现次数。 |
| 28 | `a38528d` | Support current Hugging Face audio decoders | 兼容新版 Hugging Face 音频解码对象，修复数据下载脚本的读取方式。 |
| 29 | `a5de6ba` | Fix speaker IDs for AISHELL subset manifests | 修复 AISHELL 音频 manifest 中说话人编号的解析。 |
| 30 | `bfbc83c` | Add two-speaker Mandarin mixture builder | 增加 `src/08_make_mandarin_mixture.py`，从 AISHELL 子集中选择两位说话人，生成两个干净声源和一个双人混合语音。 |
| 31 | `c8a8e6c` | Prefer downloaded two-speaker mixture as MATLAB target | 让 MATLAB 优先读取 `data/mixtures/mandarin_mix_A_B.wav`，将真实双人混合语音接入掩蔽实验。 |
| 32 | `ea4fb8c` | Update README with current Mandarin masking workflow | 更新 README，使文档与当前 MATLAB、AISHELL 和双人混合流程保持一致。 |

## 当前代码对应的研究阶段

### 已完成

- Python 音频基础分析
- 双人普通话混合语音生成
- 频道增益控制
- Look Once to Hear 源码导入
- AISHELL 子集下载和索引
- AISHELL 词典与声调统计
- MATLAB F0、能量和周期性估计
- 普通话韵律型掩蔽声生成
- 三种规则掩蔽模式
- MATLAB 读取双人混合语音

### 尚未完成

- STOI 和 ESTOI
- 中文 CER
- 声调识别率
- 普通噪声基线和语音型噪声基线
- 掩蔽参数网格搜索
- 训练标签生成
- MATLAB 神经网络
- Look Once to Hear 与 MATLAB 掩蔽模块联调
- 实时系统

## 下一阶段的提交建议

后续提交建议保持一个提交只完成一个明确任务：

1. `Add MATLAB dataset manifest loader`
2. `Add masking baseline generators`
3. `Add STOI and SNR evaluation`
4. `Add Mandarin CER evaluation`
5. `Add masking parameter sweep`
6. `Add neural network training labels`
7. `Add MATLAB masking parameter network`
8. `Connect separated speaker channel to masker`

这样可以通过 Git 历史清楚地追踪每个实验阶段。

## 当前最重要的判断

当前项目已经有一个**规则型普通话语音掩蔽模型**，但还没有神经网络。下一阶段应先使用真实 AISHELL 音频完成评价和参数搜索，再训练预测掩蔽参数的网络。

神经网络的第一版建议学习：

```text
F0、能量、周期性、频谱特征
            ↓
幅度扰动、F0 扰动、音节错位、掩蔽增益
```

而不是直接从原始波形生成掩蔽声。
