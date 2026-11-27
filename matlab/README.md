# MATLAB 语音掩蔽模型

运行 `run_masking_experiment.m` 会生成白噪声、语音型噪声和韵律竞争掩蔽。模型按指定 SNR 混合目标语音与掩蔽声，并保存 WAV、声谱图和参数文件。

在 MATLAB 中运行：

```matlab
run('matlab/run_masking_experiment.m')
```

普通话录音放在 `data/mandarin_01.wav`。没有录音时脚本会生成测试信号。
