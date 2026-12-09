# 融合掩蔽的连续性实验

输入为此前实验使用的同一条 THCHS-30 A11_2 测试录音《企业依靠技术挖潜增效……》，采样率 16 kHz，单声道 PCM16。语料来源为 [OpenSLR 18](https://www.openslr.org/18/)。输入 WAV 的 SHA-256 和模型权重 SHA-256 见 [comparison.json](comparison.json)。

旧版每次分析滑窗都重建韵律振荡器与滤波器。新版保留两者的状态，使窗口移动后仍沿用原有相位和滤波记忆。新版也平滑电平补偿的增益、稍微降低载波低通截止频率，并将 20 ms 线性交叠改为升余弦淡化。保留默认 35% 的韵母轨最高权重，便于与旧版直接对照。其余尝试记录在 [weight_sweep.json](weight_sweep.json)。

| 同 RMS 电平的试听 | 机器字错 | 3 kHz 以上能量占比 | 块边界归一化步变 P95 |
| --- | ---: | ---: | ---: |
| [只衰减的原声](dry_control.wav) | 0/32 | 1.94% | 0.902 |
| [旧融合版](baseline.wav) | 20/32 | 1.45% | 0.982 |
| [新融合版](updated.wav) | 24/32 | 1.34% | 0.796 |

字错以原录音的机器转写为参考，包含插入、删除与替换。边界指标以块交界处的相邻采样点幅差除以局部 RMS，再取活跃交界的第 95 百分位。本次共有 28 个活跃交界。指标用于描述这条录音的频谱和边界变化，机械感和自然度仍需听辨测试。直接听新版处理结果时，仍有部分原词泄漏。

16 kHz 按收音速度回放时，软件播放缓冲为 720 ms，每 240 ms 推进一步。新版最慢一块约 167 ms，32 个输出块的计算均未超预算。使用同一原录音模拟 48 kHz 设备回调，见 [callback.json](callback.json)。这两项测量均在软件环境中完成，实体耳机延迟与现场按人分离还待验证。

## 复跑

在旧版提交 `105a0488feb6d201661fbfeb991afdfa8889a242` 与新融合分支分别执行下面的回放命令。使用相同模型目录和同一个输入 WAV，以不同输出目录保存两次结果。

```bash
python -m scripts.live_rime_monitor MODEL_DIR --rate 16000 --mode hybrid --edited-share .35 \
  --paced --replay INPUT.wav --out RUN_DIR
```

在新融合分支执行：

```bash
python -m scripts.compare_hybrid_replays INPUT.wav MODEL_DIR OLD_RUN_DIR NEW_RUN_DIR results/softness
```

试听 WAV 是比较脚本从流式回放输出做 RMS 匹配后写出的 PCM16。脚本会校验延迟去除后的原声逐样本一致，并验证数字差分与原声相加等于处理输出。最终版重复运行的处理 WAV 逐字节一致。
