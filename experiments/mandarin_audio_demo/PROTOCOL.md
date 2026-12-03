# 普通话音节替换与三人声道增强

本页记录首版。复现下表数值时使用提交 [7a6627e](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/tree/7a6627e7ee2452eafeb72725ecb93df7febf7e8b)。当前脚本及结果见[音频改进版](REFINED.md)。

音频文件依次是单人原句、单人替换、三人原声、掩蔽 A 并增强 B/C、掩蔽 B 并增强 A/C、掩蔽 C 并增强 A/B。所有多人版本在同一时间轴，约 37.69 秒。会话素材为 AISHELL-4 `L_R004S02C01` 的 454.70 至 492.39 秒，约 3.8% 是标注重叠。A/B/C 分别对应 005-F / 001-M / 002-M；单人采用 THCHS-30 A11_2，登记音节来自同一读者的 A11_0 和 A11_1。

## 声母、韵母与韵律

1. 从单人原声或三人阵列分离后的每条估计声道取得 Paraformer 字级时间戳。切点向附近的低能量处微调，由 pypinyin 将识别字转换为声母、韵母标签。零声母单独匹配。标签和边界都是机器估计。
2. 每个可用时间槽选一个同一人片外语音里真实存在的普通话音节，要求新旧声母和韵母都不同。候选按时长比、基频差、接缝前后的基频差和重复代价选取，并避开登记录音里原有的相邻汉字对。保持供体音节原有的声调形状，对时长用 Praat TD-PSOLA 做有限调整，拼接边缘淡化 6 毫秒。
3. 单人用重组声替换原句。多人从数字混音扣除选中者的估计声道，并在其占优的时间放入低电平重组声。未选中两人的估计轨仅在其能量占优时最多提升 3 dB，减少重叠中把选中者串音放大的机会。所有同组输出用共同增益。

## 依据与实现

- Nakagawa 等（2024）考察音韵和韵律特征改变与语音掩蔽。本实现是数字重组和混音。[J-STAGE](https://www.jstage.jst.go.jp/article/jsmeenv/2024.34/0/2024.34_127/_article/-char/en)
- Zhou 等（2004）在普通话拼接合成中使用前一音节末端与后一音节起始基频的衔接代价。Xu（1999）区分音节内声调和句子中的焦点效应。[ISCA](https://www.isca-archive.org/interspeech_2004/zhou04c_interspeech.pdf) · [UCL](https://www.homepages.ucl.ac.uk/~uclyyix/tone_focus.html)
- 音节标签来自 [pypinyin](https://github.com/mozillazg/python-pinyin/blob/master/docs/usage.rst)，时长调整使用 [Praat TD-PSOLA](https://praat.org/manual/overlap-add.html) 的 [Parselmouth](https://github.com/YannickJadoul/Parselmouth) 接口。

## 评价

[逐个声母和韵母替换](phonetic_edits.csv) · [原文和机器转写](asr.csv) · [CER 与保留位 RMS](report.json)

单人原声的字错数为 0/32，替换声为 32/32。最终记录中，单人 32 个、多人 A/B/C 分别 120/49/30 个可用时间槽均换成不同声母和不同韵母。未对识别漏掉的音节主张同等覆盖。

| WAV | A CER | B CER | C CER | 保留人 RMS 相对原声 |
| --- | ---: | ---: | ---: | --- |
| 原声 | 15.3% | 17.2% | 11.1% | 基准 |
| 掩蔽 A | 113.9% | 17.2% | 11.1% | B +2.92 dB，C +2.97 dB |
| 掩蔽 B | 11.1% | 96.6% | 7.4% | A +2.68 dB，C +2.84 dB |
| 掩蔽 C | 13.9% | 17.2% | 125.9% | A +2.94 dB，B +2.98 dB |

多人 CER 只覆盖完全落在演示区间、至少四个标注汉字、和其他参与者重叠不超过 20 ms 的九个话轮（A 72 字、B 29 字、C 27 字）。同一模型给出时序和评分，参考文字来自语料标注。RMS 取完整输出的保留人近独说区间，反映数字电平变化。CER 可能因插入超过 100%。自然度、舒适度和强重叠时的听辨仍需测量。本轮使用八通道录音的离线阵列分离。

## 复现

需要 ffmpeg 和解压后的 [Paraformer 模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-paraformer-zh-2023-09-14.tar.bz2)。

```bash
python -m pip install numpy scipy scikit-learn sherpa-onnx==2.0.3 pypinyin==0.55.0 praat-parselmouth==0.4.7
OPENBLAS_NUM_THREADS=1 python scripts/mandarin_audio_demo.py --model-dir results/models/sherpa-onnx-paraformer-zh-2023-09-14
```

六个演示 WAV、有无重组声和增益的对照以及汇总都写到 `results/mandarin_audio_demo/`。单人原始语料使用 Apache 2.0，多人 WAV 保持 AISHELL-4 的 CC BY-SA 4.0 许可。[THCHS-30](../../data/mandarin_sentences/SOURCE.txt) · [AISHELL-4](https://openslr.org/111/)
