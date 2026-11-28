# 依赖来源

- **底层光流检测**。Jun Yu、Zhongpeng Cai、Zepeng Liu、Guochen Xie、Peng He，*Facial Expression Spotting Based on Optical Flow Features*，ACM MM 2022。定位器通过适配器调用作者仓库的 CAS 入口，以及滤波和 EMD 函数。固定提交为 `b03fe41fad509ff1d6ae810797a2fff10457bf14`。仓库内保留调用代码，`scripts/setup_upstream.ps1` 将原始实现和模型下载到本地依赖目录。[论文](https://doi.org/10.1145/3503161.3551608) · [作者仓库](https://github.com/CZP-1/ACMMM-MEGC2022--Facial-Micro-Expression-Grand-Challenge) · [挑战赛官方结果](https://megc2022.github.io/challenge.html)
- **数据**。实验采用课程组提供的 CAS(ME)³ Part A 长视频子集。原图、标注、裁切短片、轨迹和含原始人脸的演示由课程组按数据集授权交接。[CAS(ME)³ 官方资料](https://github.com/jingtingEmmaLi/CAS-ME-3)
- **长时间尺度复核**。v2 的规则分支借鉴了 Li 等人在 IAENet 中用不同时间尺度估计动作边界的思路。项目使用现有的 ROI 光流曲线估计长动作，并把证据用于候选扣分。[ACCV 2024 论文](https://openaccess.thecvf.com/content/ACCV2024/papers/Li_Learning_Interval-Aware_Embedding_for_Macro-_and_Micro-expression_Spotting_ACCV_2024_paper.pdf)
