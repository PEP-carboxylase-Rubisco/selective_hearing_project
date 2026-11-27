# Selective Hearing Project

一个**软件定义选择性听觉系统**实验项目。

项目希望让用户对不同说话人的声音进行独立控制。用户可以保留某个人的声音、降低某个人的声音，或对指定说话人的语音可懂度进行进一步掩蔽。长期方向是将目标说话人提取、普通话声调与韵律掩蔽结合起来，建立可解释的神经网络模型。

## 研究问题

在寝室等封闭环境中，用户经常无法避免听到旁人的谈话。整体降低环境音量会同时影响用户想听的声音，因此本项目研究更细粒度的声音控制方法：

1. 能否从多人混合语音中提取不同说话人的声音
2. 能否将不同说话人分配为独立的声音频道
3. 能否让用户分别控制每个频道的音量
4. 能否针对指定说话人降低语言可懂度
5. 能否利用普通话的声调、音节和韵律特征，在较低掩蔽能量下实现语音掩蔽

## 总体技术路线

```text
混合环境声音
    ↓
语音活动检测和预处理
    ↓
目标说话人提取或语音分离
    ↓
说话人嵌入匹配
    ↓
生成 Speaker Channel A、B、C
    ↓
分别调整频道增益
    ↓
对指定频道加入普通话语音掩蔽
    ↓
耳机输出
```

混合声音可以表示为：

```text
x(t) = Σ s_i(t) + n(t)
y(t) = Σ g_i ŝ_i(t) + m(t)
```

其中，(s_i(t)) 表示第 (i) 个说话人的声音，(n(t)) 表示环境噪声，(g_i) 是频道增益，(m(t)) 是后续加入的语音掩蔽声。

## 当前状态

当前项目已经完成：

- Python 音频基础处理、波形和声谱图分析
- 双人普通话混合音频生成
- 说话人嵌入示例代码
- Look Once to Hear 源码导入
- AISHELL-1 子集下载和 manifest 生成脚本
- AISHELL 词典和说话人资源导入
- 普通话声调词典统计脚本
- MATLAB 普通话韵律特征估计
- 基于 F0、能量包络和周期性的普通话语音型掩蔽声
- tone reversal、tone crossing、syllable stagger 三种掩蔽模式

当前尚未完成：

- STOI、ESTOI 和中文 CER 评价
- 声调识别率实验
- 掩蔽参数搜索
- 普通话掩蔽神经网络训练
- Look Once to Hear 与掩蔽模块的完整联调
- 实时麦克风和耳机输出

本项目当前的 MATLAB 模型是**规则型普通话韵律掩蔽模型**，神经网络将在评价数据和最佳参数标签建立后加入。

## 目录结构

```text
data/                       本地数据说明和运行时生成的数据
external/LookOnceToHear/    Look Once to Hear 参考实现
matlab/                     MATLAB 韵律分析和掩蔽模型
resource_aishell/           AISHELL 词典和说话人资源
scripts/                    数据下载脚本
src/                        Python 预处理、混合和索引脚本
results/                    本地运行结果
docs/                       项目进展和 Git 记录
```

原始音频和运行结果被 `.gitignore` 忽略，不会自动提交到 GitHub。它们需要在本地生成。

## Python 环境

建议使用 Python 3.11：

```bash
conda create -n selective-hearing python=3.11 -y
conda activate selective-hearing
python -m pip install numpy scipy matplotlib pandas soundfile librosa
python -m pip install -r requirements-data.txt
```

如果要测试说话人嵌入和 Look Once to Hear，再安装对应依赖：

```bash
python -m pip install torch torchaudio speechbrain resemblyzer
```

## 普通话数据实验

下载一个小规模 AISHELL-1 子集：

```bash
python scripts/download_mandarin_data.py --speakers 8 --utterances 20
```

建立音频索引：

```bash
python src/06_build_audio_manifest.py
```

统计 AISHELL 词典中的声调：

```bash
python src/07_build_mandarin_tone_inventory.py
```

生成双人普通话混合语音：

```bash
python src/08_make_mandarin_mixture.py
```

生成结果：

```text
data/mixtures/mandarin_source_A.wav
data/mixtures/mandarin_source_B.wav
data/mixtures/mandarin_mix_A_B.wav
```

## MATLAB 普通话掩蔽实验

MATLAB 入口文件是：

```text
matlab/run_masking_experiment.m
```

在 MATLAB 当前工作目录位于项目根目录时运行：

```matlab
run('matlab/run_masking_experiment.m')
```

程序会按照以下顺序寻找输入音频：

1. `data/mixtures/mandarin_mix_A_B.wav`
2. `data/mandarin_01.wav`
3. `data/mandarin/` 或 `data/thchs30/` 中的 WAV
4. 合成的普通话近似测试信号

主要 MATLAB 文件：

- `estimate_mandarin_prosody.m`：估计短时能量、F0、周期性和频谱质心
- `make_mandarin_phonetic_masker.m`：合成普通话语音型掩蔽声
- `run_mandarin_masking.m`：运行三种掩蔽模式和多个 SNR 条件
- `run_masking_experiment.m`：兼容旧入口

输出目录：

```text
results/mandarin_phonetic_masking/
```

详细 MATLAB 说明见：

[`matlab/README.md`](matlab/README.md)

## 主要 Python 脚本

- `src/01_audio_basics.py`：生成测试音频并绘制波形和声谱图
- `src/02_analyze_speech.py`：分析普通话语音的波形、STFT、RMS 和 dBFS
- `src/03_speaker_embedding.py`：提取说话人嵌入并计算相似度
- `src/04_make_mixture.py`：生成双人混合语音
- `src/05_channel_mix.py`：模拟人物频道增益控制
- `src/06_build_audio_manifest.py`：索引本地 WAV 文件
- `src/07_build_mandarin_tone_inventory.py`：统计普通话声调词典
- `src/08_make_mandarin_mixture.py`：生成双人 AISHELL 普通话混合语音

## Look Once to Hear

参考实现位于：

```text
external/LookOnceToHear/
```

论文：

- https://arxiv.org/abs/2405.06289
- https://doi.org/10.1145/3613904.3642057

原始代码：

- https://github.com/vb000/LookOnceToHear

当前仓库已经保存相关源码和配置，但还需要使用本项目的普通话混合数据完成数据格式适配、说话人提取验证和分离质量评价。

## 评价指标

### 语音分离

- SI-SDR
- SDR
- 目标说话人匹配准确率
- 频道间串扰

### 语音掩蔽

- STOI
- ESTOI
- 中文字符错误率 CER
- 声调识别率
- 主观语音可懂度
- 主观舒适度
- 掩蔽声能量
- 达到相同掩蔽效果所需的 SNR

中文语音实验优先使用 CER：

```text
CER = (替换数 + 删除数 + 插入数) / 参考汉字总数
```

## 后续开发路线

### 阶段一：普通话离线基线

- [x] 建立 Python 音频处理环境
- [x] 生成测试信号和声谱图
- [x] 建立双人混合音频流程
- [x] 建立频道增益控制流程
- [x] 建立 AISHELL 子集下载和索引脚本
- [x] 建立 MATLAB 普通话韵律掩蔽原型
- [ ] 运行真实 AISHELL 音频并保存实验记录
- [ ] 加入白噪声和普通语音型基线
- [ ] 加入 STOI、CER 和声调识别评价

### 阶段二：普通话掩蔽神经网络

- [ ] 搜索不同掩蔽参数组合
- [ ] 选择最佳掩蔽参数作为训练标签
- [ ] 提取 F0、能量、周期性和频谱特征
- [ ] 训练参数预测网络
- [ ] 比较固定参数和自适应参数
- [ ] 分析掩蔽能量与可懂度之间的关系

### 阶段三：目标说话人提取

- [ ] 使用预训练语音分离模型
- [ ] 输出 source_1 和 source_2
- [ ] 用说话人嵌入匹配分离结果
- [ ] 生成 Channel A 和 Channel B
- [ ] 计算分离质量和身份匹配准确率

### 阶段四：联合系统和实时原型

- [ ] 将目标说话人提取结果接入掩蔽模块
- [ ] 实时麦克风输入
- [ ] 低延迟 STFT
- [ ] 多频道交互控制
- [ ] 耳机输出
- [ ] 真实寝室声学环境测试

## Git 进展记录

每次提交的目的和项目状态见：

[`docs/GIT_PROGRESS.md`](docs/GIT_PROGRESS.md)
