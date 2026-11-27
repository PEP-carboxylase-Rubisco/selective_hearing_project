# Selective Hearing Project

一个面向封闭居住环境的**软件定义选择性听觉系统**实验项目。

项目希望让用户对不同说话人的声音进行独立控制。用户可以保留某个人的声音、降低某个人的声音，或对指定说话人的语音可懂度进行进一步掩蔽。项目的长期方向是将《Look Once to Hear》的目标说话人提取思路，与普通话声调和韵律掩蔽结合起来。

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

```math
x(t)=\sum_{i=1}^{K}s_i(t)+n(t)
```

其中 (s_i(t)) 表示第 (i) 个说话人的声音，(n(t)) 表示环境噪声。

频道控制可以表示为：

```math
y(t)=\sum_{i=1}^{K}g_i\hat{s}_i(t)+m(t)
```

其中：

- (hat{s}_i(t)) 是提取出的第 (i) 个说话人
- (g_i) 是该频道的增益
- (g_i=1) 表示保留
- (g_i=0.3) 表示降低
- (g_i=0) 表示静音
- (m(t)) 是后续加入的语音掩蔽声

## 当前阶段

当前代码先建立一个不依赖深度学习模型的最小实验闭环：

1. 生成测试音频
2. 读取或生成两个说话人的声音
3. 生成双人混合语音
4. 保存每个声源作为参考答案
5. 模拟两个独立人物频道
6. 对 B 频道设置不同增益
7. 输出处理后的 WAV 文件

当前阶段使用测试信号时，输出文件包括：

```text
data/mixtures/source_A_reference.wav
data/mixtures/source_B_reference.wav
data/mixtures/mix_A_B_0dB.wav

results/channels/channel_A_full_B_1.0.wav
results/channels/channel_A_full_B_0.3.wav
results/channels/channel_A_full_B_0.0.wav
```

这些输出用于验证数据流和频道控制逻辑。真正的语音分离模型将在这个闭环稳定后接入。

## 项目结构

```text
selective_hearing_project/
├── data/
│   ├── raw/
│   │   ├── speaker_A/
│   │   └── speaker_B/
│   └── mixtures/
├── results/
│   └── channels/
├── src/
│   ├── 01_audio_basics.py
│   ├── 02_analyze_speech.py
│   ├── 03_speaker_embedding.py
│   ├── 04_make_mixture.py
│   └── 05_channel_mix.py
├── external/
│   └── LookOnceToHear/
└── README.md
```

## 主要脚本

### `01_audio_basics.py`

生成测试音频，并绘制：

- 波形
- 声谱图

运行：

```bash
python src/01_audio_basics.py
```

### `02_analyze_speech.py`

读取：

```text
data/raw/mandarin_01.wav
```

并计算：

- 波形
- STFT 声谱图
- RMS
- dBFS
- 音频时长
- 采样率

运行：

```bash
python src/02_analyze_speech.py
```

### `03_speaker_embedding.py`

使用 Resemblyzer 提取两个注册语音的说话人嵌入，并计算余弦相似度。

需要准备：

```text
data/raw/speaker_A_enroll.wav
data/raw/speaker_B_enroll.wav
```

运行：

```bash
python src/03_speaker_embedding.py
```

当前脚本用于验证说话人嵌入的基本身份区分能力。

### `04_make_mixture.py`

生成双人混合语音。

如果存在：

```text
data/raw/speaker_A/*.wav
data/raw/speaker_B/*.wav
```

脚本会读取两位说话人的第一条 WAV 文件。没有真实录音时，脚本会自动生成两个测试信号。

运行：

```bash
python src/04_make_mixture.py
```

### `05_channel_mix.py`

模拟两个独立人物频道的增益控制。

运行：

```bash
python src/05_channel_mix.py
```

它会生成三种条件：

- B 频道增益为 1.0
- B 频道增益为 0.3
- B 频道增益为 0.0

## 数据格式

第一阶段建议使用：

- WAV
- 单声道
- 16 kHz
- 16 bit
- 每条 3 至 8 秒普通话语音

建议的数据组织方式：

```text
data/raw/
├── speaker_A/
│   ├── 001.wav
│   ├── 002.wav
│   └── ...
├── speaker_B/
│   ├── 001.wav
│   ├── 002.wav
│   └── ...
├── speaker_A_enroll.wav
└── speaker_B_enroll.wav
```

说话人注册语音用于提取人物特征。多人混合语音用于测试语音分离和频道匹配。

## 环境安装

建议使用 Python 3.11 和独立 Conda 环境：

```bash
conda create -n selective-hearing python=3.11 -y
conda activate selective-hearing
```

安装第一阶段依赖：

```bash
python -m pip install numpy scipy matplotlib pandas soundfile librosa
```

安装说话人嵌入和深度学习依赖：

```bash
python -m pip install torch torchaudio speechbrain resemblyzer
```

语音分离和完整《Look Once to Hear》复现所需的依赖较多，建议在单独环境中安装。参考代码位于：

```text
external/LookOnceToHear/
```

## 参考论文和代码

### Look Once to Hear

Veluri 等人在 CHI 2024 提出了目标说话人听觉系统。用户通过短暂注视目标人物，获得一段带噪声的注册语音，系统从中提取目标说话人的特征，并在后续混合环境中提取目标语音。

论文：

- https://arxiv.org/abs/2405.06289
- https://doi.org/10.1145/3613904.3642057

代码：

- https://github.com/vb000/LookOnceToHear

本项目借鉴其目标说话人注册、说话人嵌入和目标语音提取思路，并将输出扩展为多个可控制的人物频道。

### 普通话声调与语音可懂度

Chen、Wong 和 Hu 研究了普通话词汇声调轮廓对句子可懂度的影响。研究比较了原始声调、平坦声调和随机声调，并测试了安静环境和语音型噪声环境。

论文：

- https://pubmed.ncbi.nlm.nih.gov/24023383/
- https://doi.org/10.1044/1092-4388(2013/12-0324)

该研究为本项目的普通话声调掩蔽模块提供语言学依据。

## 评价指标

后续实验计划同时使用客观指标和主观测试。

### 语音分离

- SI-SDR
- SDR
- 目标说话人匹配准确率
- 频道间串扰

### 语音掩蔽

- STOI
- ASR 词错误率
- 主观语音可懂度
- 主观舒适度
- 掩蔽声能量
- 达到相同掩蔽效果所需的 SNR

项目中需要区分两个目标：

- 目标频道提取时，希望尽可能保留目标语音
- 被遮蔽频道处理时，希望降低语言可懂度

## 后续开发路线

### 阶段一：完成离线双人频道

- [x] 建立 Python 音频处理环境
- [x] 生成测试信号和声谱图
- [x] 建立双人混合音频流程
- [x] 建立频道增益控制流程
- [ ] 加入真实普通话录音
- [ ] 验证说话人嵌入区分能力

### 阶段二：接入语音分离

- [ ] 使用预训练语音分离模型
- [ ] 输出 source_1 和 source_2
- [ ] 用说话人嵌入匹配分离结果
- [ ] 生成 Channel A 和 Channel B
- [ ] 计算分离质量和身份匹配准确率

### 阶段三：加入普通话语音掩蔽

- [ ] 生成白噪声基线
- [ ] 生成语音型掩蔽
- [ ] 提取 F0、能量包络和音节时间结构
- [ ] 实现平调和随机声调掩蔽
- [ ] 实现声调与韵律联合掩蔽
- [ ] 比较不同掩蔽条件下的可懂度

### 阶段四：实时系统

- [ ] 实时麦克风输入
- [ ] 低延迟 STFT
- [ ] 实时目标语音提取
- [ ] 多频道交互控制
- [ ] 耳机输出
- [ ] 真实寝室声学环境测试

## 当前项目的研究定位

本项目将目标说话人提取、人物频道控制和普通话语音可懂度掩蔽结合起来，研究用户是否能够对不同说话人建立独立的听觉控制关系。

最终希望实现：

```text
听见谁
降低谁
遮蔽谁
理解谁
```

这些控制可以通过软件完成，硬件部分保持在普通麦克风、电脑和耳机的范围内。
