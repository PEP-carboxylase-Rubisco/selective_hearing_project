# 新三人普通话对话语料：来源比较与筛选方案

首选 SmoothConv，从真实多人会话中筛选恰好三位活跃说话人的连续片段。

- Dataset: https://huggingface.co/datasets/qualialabsAI/SmoothConv
- Project: https://github.com/qualialabsAI/SmoothConv-DuplexConv

| 语料 | 配置 | 价值与限制 |
|---|---|---|
| SmoothConv | 100.53 小时、2503 条录音；分离评测集含 2–4 人 | 自然中文多人对话，标注包含 speaker、channelIndex、时间戳、话轮和重叠；没有公开地域/口音字段，须人工试听 |
| AliMeeting | 118.75 小时；每场 2–4 人；八通道远场阵列及参与者耳机录音 | 可选三人会议，多通道有利于声道控制；口音地域字段未核实 |
| MagicData-RAMC | 180 小时、351 组双人对话 | 有说话人地域信息，但只有双人形式，不满足本轮三人要求 |
| MISP-Meeting | 真实会议，4–8 人，八麦克风阵列及个人耳机录音 | 自然多人互动，但通常超过三人 |

## 口音筛选

SmoothConv 公开标注没有明确的出生地或口音地域字段。先由脚本筛选三人活跃、音量相近、话轮丰富的候选，再人工试听并记录复核结果。不能根据姓名、性别或音色推断籍贯，也不能把自动口音分类当作事实。

如果“必须有地域元数据证明非北京”是硬性条件，MagicData-RAMC 的地域信息更合适，但它只能提供双人对话。不能把两组录音拼成三人对话。

## 筛选标准

默认使用 20 秒连续窗口，每 5 秒滑动一次：
- 恰好三位说话人各自至少有 2.5 秒有效发言；
- 最长与最短发言时长比不超过 1.6；
- 话轮切换至少 3 次；
- 标注重叠比例不超过 18%；
- 若 channelIndex 与 WAV 声道一对一，三人发言 RMS 中位数跨度不超过 5 dB；
- 若声道映射无法验证，不伪造音量平衡指标，改为人工试听记录。

运行：

```bash
python scripts/select_smoothconv_three_speaker_windows.py --root /path/to/SmoothConv --output results/smoothconv_candidates.csv --window 20 --step 5 --max-duration-ratio 1.6 --max-level-spread-db 5 --max-overlap-ratio 0.18
```

脚本输出候选时间窗、三人发言时长、话轮切换数、重叠比例，以及声道映射可验证时的 RMS 差异。口音字段明确标记为 `manual_listening_required`。

## 数据使用原则

- 不将原始语料音频提交到 Git 仓库。
- 记录数据集名称、许可、文件名、片段时间窗、匿名说话人 ID 和筛选指标。
- 只选同一场真实会话的连续片段；不跨录音抽取三人拼接。
- 处理输出只使用当前测试片段波形或从它分离得到的声道估计，不插入登记录音。
