# 多人普通话声道控制

[真实会话运行验收](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46838794084) · [下载离线 Demo](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/actions/runs/46838794084/artifacts/15583536269)

下载解压后，用电脑浏览器打开 mandarin_channels.html。两段各 32 秒，保留真实交谈与停顿。每段提供三位人物供选择。先听原混合，再使用单听选中声道确认是谁，随后分别选择一位混淆和另一位加强。页面用同一时钟混合内嵌 PCM 声道。附有两段原混合及固定选择的处理 WAV。

## 模型和评价

AISHELL-4 的两段长记录使用测试窗口以外的独说片段登记。模型先用空间协方差估计时频掩码，再用登记时的多频带能量比和相位训练分类器，为每个时间帧估计人物概率。评价标签来自 RTTM，模型只读取登记片段及测试混合音。处理保留原混合、扣减选中轨的 96%、添加受该轨活动约束的低电平合成混淆声，并给加强轨增加 50%。混淆声以平滑声母、韵母和声调模板生成，掩蔽收益须在固定增益对照下另测。

下表为独说电平相对同一参考麦克风的变化。独说至少 0.6 秒的目标共 10 个会话和人物组合，其余人物配对共 42 个。数值均为中位数。

| 分离方式 | 目标混淆 | 目标加强 | 其他人受混淆影响 |
|---|---:|---:|---:|
| 两麦克风 | -2.488 dB | +1.163 dB | -1.001 dB |
| 八麦克风 | -3.174 dB | +1.482 dB | -0.884 dB |
| 八麦克风加人物概率 | -10.868 dB | +3.178 dB | -0.115 dB |

本轮八麦克风加人物概率的最弱目标衰减约 6.03 dB，最大其他人误衰减约 0.94 dB。真实重叠语音的分离质量及真人听写正确率尚待测量。浏览器交互通过模拟播放接口测试，数值结果来自真实录音的离线渲染。[逐人测量](results.json)

## Look Once to Hear 联调

已有登记和提取入口现在共用同一个混音模块。传入可用的 embed 和 tsh 权重后，可用如下命令执行。上游作者在 issue 11 说明已清理公开权重，神经推理未运行，本轮渲染来自空间阵列后端。

```bash
python -m hearing.lo2h --runs /path/to/runs enroll Alice alice.wav registry/
python -m hearing.lo2h --runs /path/to/runs enroll Bob bob.wav registry/
python -m hearing.lo2h --runs /path/to/runs split meeting.wav registry/ results/neural --target Alice --enhance Bob
```

运行 `python scripts/dialogue_channel_demo.py` 复现阵列版，依赖 Python 3.11、numpy、scipy、scikit-learn 和 ffmpeg。输出位于 results/dialogue_channel_demo。

## 目录检查

- data 和 resource_aishell 保存可复现录音、词典、说话人资料和出处。当前及历史实验仍引用这些内容。
- external/LookOnceToHear 保存模型、训练配置和数据准备依赖，后续接权重需要这些文件。
- matlab 是已记录在项目说明中的分析路线。src 是早期学习脚本和数据索引入口。
- experiments 下保留实验协议和评分。历史混语种实验的署名合并到协议，单独的 third_voice 子目录已移除。

素材为 AISHELL-4，Fu 等，Interspeech 2021。使用既有实录生成处理片段，音频按 CC BY-SA 4.0 分发。[语料出处](https://openslr.org/111/)
