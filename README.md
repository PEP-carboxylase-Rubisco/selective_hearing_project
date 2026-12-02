# Selective Hearing Project

软件定义的选择性听觉实验。项目研究如何从普通话多人会话中提取说话人声道，对指定声道降低音量和语音可懂度，并独立增强另一个声道。

## 多人 Demo

[运行记录与试听说明](experiments/channel_control/PROTOCOL.md) · [历次实验](experiments/INDEX.md)

当前离线 Demo 使用 AISHELL-4 的真实中文会话。先听原混合，再单听各说话人，最后选择要混淆与增强的人物。当前结果来自八麦克风空间分离与人物概率估计。独说区间的电平变化已记录，重叠语音分离和真人听写仍待验证。

从项目根目录运行阵列版。需要 Python 3.11 和可在命令行调用的 ffmpeg。

```bash
python -m pip install numpy scipy scikit-learn
python scripts/dialogue_channel_demo.py
```

输出位于 `results/dialogue_channel_demo/`。Look Once to Hear 登记、提取和频道控制命令见[实验协议](experiments/channel_control/PROTOCOL.md#look-once-to-hear-联调)，运行神经推理需要匹配的模型权重。普通话混淆声的单句实验与评价记录可从[实验索引](experiments/INDEX.md)查阅。

## 目录

| 目录 | 内容 |
| --- | --- |
| [hearing/](hearing/) | 分离、声道控制和语音掩蔽模块 |
| [scripts/](scripts/) | 当前 Demo、实验与评价入口 |
| [experiments/](experiments/) | 实验协议、试听和测量记录 |
| [data/](data/) | 小型测试录音与数据出处 |
| [external/LookOnceToHear/](external/LookOnceToHear/) | 上游模型源码及配置 |
| [archive/](archive/) | 早期 MATLAB、双人示例、语料工具和项目说明 |
