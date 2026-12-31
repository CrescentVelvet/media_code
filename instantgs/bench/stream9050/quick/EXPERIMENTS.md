# 快速边拍边算与查看续训复核

结论、测试范围和限制见 [§38](../../../APP_CHANGES_k9050.md#k9050-38) 和 [§39](../../../APP_CHANGES_k9050.md#k9050-39)。表内只保留数值和内容摘要，不入库人像、原始日志或签名材料。

| 记录 | 如何读 |
|---|---|
| [runs.csv](runs.csv) | 一行对应手机的一次首版模型，firstMs 为计划末帧到首帧，byStop 是计划末帧前完成的步数，beforeFinal 是最终姿态生效前完成的步数。fps 只在真实取景组有值 |
| [levels.csv](levels.csv) | extra 是累计追加步数，afterFirstMs 为初次交换到更新交换，workMs 是续训任务调用累计墙钟时间，包含写 PLY，gpuMs 是 GPU 训练和剪枝累计，loadMs 是本次加载耗时，delta 相对同一个首版 |
| [views.csv](views.csv) | 每模型 5 个留出视角的全图和固定人脸框 PSNR，extra 为 0 时指首版。lastTwo 使用每组按时间排序的最后两张留出图 |
| [motion.csv](motion.csv) | 每次脚本转动的输入次数及 EGL 成功交换数。fps 为提交帧数除以窗口秒数。submitted 统计转动期间新提交的训练步数，inFlight 表示刚开始转动时已有任务在执行 |

场景编号读作字符串。A / B / C / E / F / G 为快速预算筛选，O 为关取景停拍后训练。P / Q 为开取景的停拍后训练与在线训练。U / T / N 依次是快速无续训、较大学习率、温和学习率。W / V / J 是均衡对应三组。Y 仅在第 80 步显示更新。X 是 004 早期排障，模拟拖动后等到手动切换视角才恢复，排除出所有统计。各组首版独立重建，同一行程里的各次更新才严格配对。

## 复算

本机留档采用 Stream88 根目录，每组人像保存 split.json、registration.json、input.bin、extra.npz，各次运行在同名子目录中。运行时保留首帧时的 record.json，另存续训后的 updated.json，附 training.json、capture.json、front.json、cameras.json、input.bin、scene.ply 和模型编号文件 ok。有模拟拖动时保存 motion.json，有续训时另存 refine.json 和对应 refine20.ply、refine40.ply、refine80.ply。Y 只产生最后一份。主评分器还读取历史 AdaptivePortrait 对照。

```bash
base='/mnt/d/dataset/测试数据/训练结果/端侧部署'
root="$base/InstantGS_复核_20270101/Stream88"
python instantgs/bench/face9050/measure.py "$base/InstantGS_复核_20261230/AdaptivePortrait" "$root" --adaptive-pairs --cached-gsplat
python instantgs/bench/stream9050/score_refinement.py "$root" --cached-gsplat
python instantgs/bench/stream9050/collect_quick.py "$root"
```

沿用[隔离回放工程](../EXPERIMENTS.md)和签名流程。先在主工程生成 runtime，再复制独立工程，依次调用 instrument_replay.py（主工程、副本）、instrument_stop.py（副本）、instrument_refine.py（主工程、副本）。测试页固定以均衡选项进入，训练器收到的实际配方、步数、相机和点数以日志校验。独立沙箱子目录为 studio_stream60。每次使用 collect_quick.spec(tag, case) 得到对应的 im 参数，重新启动一次应用。不得把测试工程安装给普通用户。P / Q 需要单独获得真实取景授权，脚本只取计数和时间，正式应用不含模拟拖动和自动试验入口。

`76_check_capture.cjs` 和 `89_check_refine.cjs` 以 DevEco SDK 的 typescript.js 路径为参数，用 Node 检查拍摄重试、清理、档位、后台、加载失败和退出时释放。
