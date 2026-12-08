# Selective Hearing Project

## 项目解决什么问题

在共享寝室里，听者可能想继续听清两位室友的谈话，同时减少第三个人说话内容带来的干扰。这个项目探索按人控制普通话语音可懂度。离线多人实验可以对已分离的目标人声单独施加掩蔽，再与其他人的声音混合。实时监听入口目前处理一路麦克风输入，现场多人按人提取仍待接入。

## 克隆后怎么用

在 Python 3.11 环境中运行。实时试听时，用电脑麦克风采集，并将有线耳机设为默认音频输出。

```bash
git clone https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project.git
cd selective_hearing_project
git switch hybrid-rime-prosody
python -m pip install numpy scipy sounddevice
python -m scripts.live_prosody_monitor
```

按 `Ctrl+C` 停止。需要指定设备时，用 `python -m scripts.live_prosody_monitor --list-devices` 查看编号，再用 `--input-device` 和 `--output-device` 选择。

运行逐音节韵母版前，安装额外依赖，并下载、解压 [Paraformer 普通话模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2)。下面的路径指向含有 `model.int8.onnx` 和 `tokens.txt` 的目录。

```bash
python -m pip install sherpa-onnx pypinyin
python -m scripts.live_rime_monitor /path/to/model --mode rime
```

将 `--mode rime` 改为 `--mode hybrid` 可试用两种方法的融合版。逐音节版和融合版默认有约 720 ms 的软件播放缓冲，另加设备延迟。

## 两种掩蔽原理

- **逐帧韵律法（ProsodyMask）**从每个短窗估计原声的基频和能量，再用预设共振模板合成带有相似音高起伏与强弱节奏的替代声。
- **逐音节韵母法（Mandarin Syllable Rime）**用本地语音识别估计字的时间位置，转成拼音后，用声母筛选候选韵母，修改元音段的频谱包络，并尽量保留原有起音和音高走势。

## 汉语语音模型

模型用**声母、韵母和声调**表示普通话音节，通过一张声母与候选韵母的搭配表约束替换范围。候选元音以前三个共振峰（F1、F2、F3）描述，信号处理程序据此改变原声的元音音色。比如，识别到“企”时，可保留 `q` 的起音，把 `i` 的共振结构改向 `ia`，音高走势由原录音提供。音节定位使用预训练的 Paraformer，韵母处理使用搭配规则和共振峰模板。
