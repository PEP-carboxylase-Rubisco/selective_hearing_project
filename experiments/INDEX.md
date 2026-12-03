# 实验成果索引

| 实验 | 成果 |
|---|---|
| 音频基础 | [生成脚本](../archive/examples/01_audio_basics.py)、[历史测试音与声谱图](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/tree/8446585e118069a02dbe94f0f500f58ef5ac9141/experiments/audio_basics) |
| 真人普通话四声 | [信掩比验收](ma_pilot/checks.csv)；运行 `python scripts/verify_ma_pilot.py` 生成 12 个刺激和听辨页，打开 `results/ma_verified/listen.html` |
| 双人双麦克风 | [24 个声道评分](stereo_channel_pilot/scores.csv) |
| 早期混语种三人验证 | [评分与协议](legacy_mixed_language/) |
| 全普通话三人 | [协议](three_mandarin/protocol.txt)、[运行结果](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46588902407) |
| 普通话声母与鼻韵尾 | [结果与限制](mandarin_cues/RESULTS.md) |
| 普通话关键词盲听 | [分组与评分说明](mandarin_listening/PROTOCOL.md) |
| 普通话竞争音 | [合成与试听](phonetic_competitor/RESULTS.md)、[相对到达延迟实验](phonetic_competitor/LATENCY.md)、[逐项测量](phonetic_competitor/timing.csv)、[长句与真实会话](phonetic_competitor/CONTINUOUS.md) |
| 整段语音替换 | [试听与验收](phonetic_competitor/FULL_TURN.md) |
| 单人普通话整句掩蔽 | [试听协议](single_sentence_mask/PROTOCOL.md)、[六句音频验收](single_sentence_mask/report.json) |
| 单人低电平混合掩蔽 | [试听协议](quiet_sentence_mask/PROTOCOL.md)、[逐句电平](quiet_sentence_mask/report.json) |
| 单人平滑掩蔽与白噪声对照 | [试听协议](soft_sentence_mask/PROTOCOL.md)、[逐句电平和起伏](soft_sentence_mask/report.json) |
| 电脑现场 Demo | [整句加性混合对照](friday_demo/PROTOCOL.md)、[电平验收](friday_demo/report.json) |
| 多人物声道控制 | [离线 Demo 与第 1 轮评估](channel_control/PROTOCOL.md)、[第 2 轮重叠与中文 CER](channel_control/ROUND_02.md) |
| 单人和三人汇报 Demo | [真人普通话音节重组、六段试听与机器识别结果](native_mandarin_demo/PROTOCOL.md) |
| PPT 音频版 | [按声母和韵母换音节、增强其余声道与逐句转写](mandarin_audio_demo/PROTOCOL.md) |
| PPT 音频改进版 | [减少喷麦、数字反相抵消和保留人清晰化](mandarin_audio_demo/REFINED.md) |
| PPT 均衡会话版 | [单人开头修复、新会话筛选和机器转写](mandarin_audio_demo/BALANCED.md) |
| PPT 短会话版 | [19.54 秒对话、短语拼接与转写结果](mandarin_audio_demo/SHORT.md) |
| 原声源位普通话混淆（新） | [Source-only 算法协议](source_only_mask/PROTOCOL.md) |
| 新三人对话语料筛选 | [语料来源与筛选标准](corpus_selection/THREE_SPEAKER_CORPUS.md)、[候选窗口脚本](../scripts/select_smoothconv_three_speaker_windows.py) |

新的运行产物先写入 results/。正式验收的说明和统计归档在这里，完整 WAV 与逐条表由对应 Actions 运行提供。Actions 下载链接有保留期限，可按对应提交重跑。
