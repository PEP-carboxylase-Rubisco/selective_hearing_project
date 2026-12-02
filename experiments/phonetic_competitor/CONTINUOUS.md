# 连续语音竞争音实验

[工程验收](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46825700892) · [单人长句](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46825700892/artifacts/15577936974) · [实录多人对话](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46825700892/artifacts/15577717725)

试听同一目录中的 original、attenuation、same_tone、competitor。competitor_only 是单独的竞争音。每组共享输出增益。只给当前模型支持的音节生成竞争音，借助转写和近似音节边界定位。声母和韵母保持相同，改变声调。每个事件对局部衰减语音的信掩比为 +4.44 dB。同声调与竞争声调的能量相同，均局限在事件区间。

多人使用 AISHELL-4 实录，按 RTTM 标注找到选中人物的独说轮次，再用 TextGrid 转写估计音节边界。独说范围外的数字混音逐样本一致。这个实验验证竞争音合成和混音，自动人物识别、真人可懂度及耳机往返延迟仍待验证。

| 片段 | 时长 | 竞争音事件 | 覆盖时长 |
|---|---:|---:|---:|
| A12_4.wav.mp3 | 7.49 s | 2 | 0.40 s |
| A12_5.wav.mp3 | 6.09 s | 2 | 0.37 s |
| L_R004S01C01 | 120.00 s | 5 | 0.79 s |
| L_R004S02C01 | 120.00 s | 5 | 0.74 s |

逐项数值见 [continuous.json](continuous.json)。语料来源及许可证随试听包提供。
