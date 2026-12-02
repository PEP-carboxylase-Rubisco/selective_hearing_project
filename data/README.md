# 普通话语音数据

仓库保留了[单句录音](mandarin_sentences/)、[声道试验素材](channel_pilot/)和[四声录音](tone_pilot/)。实验录音来源、评估与多人 Demo 见[实验索引](../experiments/INDEX.md)。

## 复现早期 AISHELL-1 双人实验

在仓库根目录执行：

```bash
python -m pip install -r archive/aishell/requirements.txt
python -m pip install scipy
python archive/aishell/download_mandarin_data.py --speakers 8 --utterances 20
python archive/examples/06_build_audio_manifest.py
python archive/examples/07_build_mandarin_tone_inventory.py
python archive/examples/08_make_mandarin_mixture.py
```

AISHELL-1 音频与数据集清单写入 `data/mandarin/`，双人混音写入 `data/mixtures/`。完整 THCHS-30 下载脚本见[归档](../archive/aishell/download_thchs30.py)。

声调统计脚本独立下载并校验 AISHELL-1 词典，缓存到 `data/mandarin/lexicon.txt`。
