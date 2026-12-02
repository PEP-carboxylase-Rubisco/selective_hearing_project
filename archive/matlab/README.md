# MATLAB 普通话韵律与掩蔽实验

在 MATLAB 中将当前目录设为仓库根目录，然后运行：

```matlab
run('archive/matlab/run_masking_experiment.m')
run('archive/matlab/evaluate_mandarin_masking.m')
run('archive/matlab/run_ma_pilot.m')
```

第一个脚本从语音估计基频、能量和周期性，合成三种韵律掩蔽音，并在多个信噪比下混合。它优先使用 `data/mixtures/mandarin_mix_A_B.wav`，其次使用 `data/mandarin_01.wav` 或本地语料中的 WAV。没有录音时使用合成测试信号。评价脚本读取首个脚本写入 `results/mandarin_phonetic_masking/` 的结果。

四声实验使用 [data/tone_pilot/](../../data/tone_pilot/) 的原始录音，比较平直和反转 F0 的合成掩蔽音，输出至 `results/ma_pilot/`。
