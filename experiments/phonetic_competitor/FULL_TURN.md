# 整段语音替换验收

[单人原声与处理对照](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46829904307/artifacts/15578723954) · [真实会话对照](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46829904307/artifacts/15579643345)

上一轮每句插入两个竞争音。其余原声仍提供上下文。本轮将目标独说段整段替换。波形切成 60 ms 短片，改变顺序和方向，并用 30 ms 步长与 Hann 窗平滑重叠。替换声匹配原段 RMS。同一组导出文件共用增益。单人全段原声直通增益为零。RMS 是信号测量，听感响度由听者评价。

| 素材 | 替换时长 | 可保留的范围 |
|---|---:|---|
| A12_4 | 7.49 s | 全部录音处理 |
| A12_5 | 6.09 s | 全部录音处理 |
| L_R004S01C01 | 43.76 / 43.78 s | 目标独说段，首处 74.30 s |
| L_R004S02C01 | 28.94 / 28.94 s | 目标独说段，首处 71.94 s |

会话预先使用 RTTM 指定目标发言。目标独说处理区间外逐样本一致。边界有 5 ms 渐变，极短独说与多人同时发言沿用原混音。单人 PCM 回读后两组 RMS 误差均小于 0.001 dB。代码与音频生成通过 [GitHub Actions](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46829904307)。

本实验给出整段时间重排的声学对照。短片重排与普通话音系竞争属于两种处理。完整句子能否被复述、听者是否觉得不舒服、真实耳机里的直达声和实时延迟仍需实测。逐区间参数见 [full_turn.json](full_turn.json)。
