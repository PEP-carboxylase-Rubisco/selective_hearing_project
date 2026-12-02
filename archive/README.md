# 早期实验归档

| 路径 | 用途 |
| --- | --- |
| [matlab/](matlab/) | MATLAB 韵律分析、掩蔽与四声实验 |
| [examples/](examples/) | 音频基础、说话人嵌入、双人混音、索引与声调统计 |
| [aishell/](aishell/) | AISHELL-1 和 THCHS-30 下载脚本 |
| [PROJECT_HISTORY.md](PROJECT_HISTORY.md) | 原项目主页中的研究问题、技术路线和早期进度 |

从仓库根目录运行示例。数据下载与双人实验入口见[数据说明](../data/README.md)，MATLAB 入口见[MATLAB 说明](matlab/README.md)。早期的 [AISHELL `speaker.info`](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/blob/c1f44ad29c222bfd74e1e7015b301ed0beb01021/resource_aishell/speaker.info) 可从历史提交取回。

声调统计脚本首次运行会按需获取 OpenSLR 词典并校验内容。离线时可从[历史提交](https://github.com/PEP-carboxylase-Rubisco/selective_hearing_project/blob/7f463738f243b4ccdb8ad57d052c15bf3d22c198/archive/aishell/lexicon.txt)取回词典，放入 `data/mandarin/lexicon.txt`。
