# 实时融合掩蔽的延迟测量

当前验证的是单路麦克风到耳机的数字监听。处理线程保留振荡器和滤波器状态。每收齐一块，识别器查看选定数量的历史块、待输出块及一个后续块。每个输出块带有对应的原始输入时间，播放端按块序号播放。迟到时该块静音，计入漏播次数。

推荐实验设置为 120 ms 一块和 3 块历史。识别每次处理约 600 ms 的上下文，其中额外前瞻 120 ms。播放调度给收齐当前块、收齐后续块和处理各留约一个块的时间，总软件延迟 360 ms。原 240 ms 默认设置可作对照。

## 实验结果

使用和 [上一轮](../hybrid_softness_v2/REPORT.md) 相同的 16 kHz PCM16 录音。输入 SHA-256 为 `cfdbf77fbc13cc90efb25f8bd2636274e17f28ff0b8268ee865eefb3c3ef6c62`。机器字错以该原录音的 32 字机器转写为参考。同电平衰减对照各为 0/32。

| 块长 | 历史块数 | 软件延迟 | 最慢处理块 | 超预算块数 | 机器字错 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 240 ms | 3 | 720 ms | 139.8 ms | 0/32 | 24/32 |
| 160 ms | 4 | 480 ms | 105.2 ms | 0/48 | 26/32 |
| 120 ms | 6 | 360 ms | 128.0 ms | 3/64 | 25/32 |
| 120 ms | 3 | 360 ms | 100.6 ms | 0/64 | 23/32 |
| 100 ms | 3 | 300 ms | 93.9 ms | 0/77 | 31/32 |

选 120 ms 和 3 块历史是为了保留更大的计算余量，并减少本次样本中退到纯韵律处理的窗口。100 ms 候选的计算余量小，字错变化也需要真人听辨。报告中的计算超预算次数来自按收音速度回放。48 kHz 模拟设备另验证了 120 ms 设置的播放调度。400 次回调中有 64 个输出块读到了匹配的原始输入时间戳，0 丢块和 0 漏播。模拟设备注入了 13 ms 的硬件延迟，报告读回 373 ms，等于 360 + 13 ms。这个数值用于检查测量代码。

[回放报告](replay_120ms.json) · [所有候选](sweep.json) · [模拟回调报告](callback.json)

## 上机方法

先用一台支持同一采样时钟的双工 USB 音频接口接麦克风与有线封闭式耳机。也可先用 Mac 自带输入与有线输出验证通路。用 `python -m sounddevice` 查设备编号，并确认输入、输出支持 48 kHz。模型目录须包含 `model.int8.onnx` 与 `tokens.txt`。

```bash
python -m scripts.live_rime_monitor MODEL_DIR --mode hybrid --rate 48000 \
  --block-ms 120 --history-blocks 3 --low-device-latency \
  --input-device INPUT_ID --output-device OUTPUT_ID \
  --latency-report results/hybrid/latency.json
```

停止监听后，报告给出成功播出的块的 ADC 到 DAC 延迟中位数和 P95，以及丢块和漏播。测量使用同一 PortAudio 流的采集和播放时间戳。若设备不给出有效时间戳，对应指标为 null。要测到耳边的实际延迟和原声泄漏，在耳罩内布置测量麦克风，用可辨认的测试脉冲或互相关对齐收音与耳机输出。门缝、耳罩密封和设备缓冲都会影响实际体验。

仓库回放命令如下：

```bash
python -m scripts.live_rime_monitor MODEL_DIR --mode hybrid --rate 16000 \
  --block-ms 120 --history-blocks 3 --paced --replay INPUT.wav --out results/hybrid
```

## 数字对齐与声学路径

对于一条已经提取的目标轨，把它与原混音按样本时间对齐，缓存混音到处理结果可以输出的时刻，再使用“对齐混音减去对齐目标，加回处理目标”。现在的实时入口处理一路输入。现场按人提取与混音回填仍需接入。

耳机之外的直达声沿空气传播，需要靠封闭耳罩和耳机原有的降噪能力减弱。若另做耳边声学抵消，需要参考麦克风、耳边误差麦克风、可控的扬声器和独立的低延迟控制链路。参考声到耳边的时间要给电子处理和扬声器传播留下余量。融合算法的音节前瞻应留在数字监听通路，声学抵消单独测量。参见 [前馈主动降噪耳机因果性研究](https://www.sciencedirect.com/science/article/pii/S0003682X1400005X) 和 [PortAudio 时间戳说明](https://portaudio.com/docs/v19-doxydocs-dev/structPaStreamCallbackTimeInfo.html)。
