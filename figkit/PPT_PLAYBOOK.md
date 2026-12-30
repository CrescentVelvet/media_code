# PPT 制作手册（slidep 原生页）· 流程与踩坑

> **与 `SPEC.md` 的分工**：`SPEC.md` 管「长什么样」（画布 / 色板 / 层级 / 组件 / 自检，附录 B 是 pptx 原生页的配色规格）；
> 本手册管「怎么做出来、怎么改不炸」（工程落点、slidep 命令、增删页后的收尾、验收手段）。
> 配色与版式一律以 `SPEC.md` 附录 B 为准，本手册不重复。
>
> **来源**：2026-12-28 `20261228-E6-2五方对比A1A2B2B3.pptx`（37 页，含 17 页视频页 / 85 段 mp4）的实际制作与多次改稿，
> 以及 2026-12-04 `20261204-海思vsFineSplatvsMVP对比.pptx`（54 页）的经验。标注「本次实测」的条目均可在该稿源码与 `_shots` 外的命令记录中回溯。

---

## 0. 工程落点（照抄这套目录，别再临时发明）

```
D:\ppt\
├── YYYYMMDD-标题.pptx                    # 成品（唯一交付物）
└── _src\YYYYMMDD-标题\                   # 源码工程
    ├── YYYYMMDD-标题.pptx                # 工作稿（slidep 直接改这个）
    ├── YYYYMMDD-标题.bak_before_xxx.pptx # 结构改动前的备份（见 §6）
    ├── DESIGN.md                         # 需求对齐 / 风格路由 / 页表 / 素材清单 / 自检
    ├── slides\NN_xxx.slide               # 每页一份 DSL（JSX）
    ├── slides_video\vNN_caseN.slide      # 视频页 DSL（与 slides 分开，避免误 replace）
    ├── assets\{video,poster}\            # 视频 CRF 副本 + 首帧封面
    └── _shots\                           # 历史截图（**新流程不再截图**，见 §4）
```

- 成品与工作稿是**两份文件**，改完必须同步并 `md5sum` 比对（本次实测：曾出现两份不一致，交付前才追平）。
- 一次改动只动工作稿，最后一次性拷贝到 `D:\ppt\`。

---

## 1. 标准流程

| 场景 | 做法 |
|---|---|
| 新建 | `slidep create deck.pptx` → 逐页 `slidep page append --dsl-file slides/NN.slide` |
| 加一页 | 写 DSL → `slidep lint` 预检 → `slidep page insert-before --page-index K`（**K 是插入位置的 0 基索引**） |
| 改一页 | 改 DSL → `slidep lint` → `slidep page replace --page-index K`（⚠️ 见 §3.1，会清掉该页视频/图片） |
| 改文字/页码 | `slidep edit call replace_text_on_slide_page`（批量，末尾加 `save_file`） |
| 删页 | `slidep page delete --page-indexes 2,5,7`（按**操作前**页序一次定位） |
| 验收 | `slidep inspect` 导出 Markdown + zip 统计媒体（见 §4） |

`slidep` 在 Git Bash 里已在 PATH（`…/node/versions/22.23.4-6/slidep`）；走 node 直调时用
`node …/node_modules/@tencent/slidep/dist/index.js`。

写页内置 lint，**只有 `lint.ok === true` 才提交**；校验拒绝时保留旧页，不会写坏。
lint 报过的典型：`child-containment`（子元素超出父框，本次 13.slide 首次提交被拦，改尺寸后通过）。

---

## 2. 本次实际用到的命令（可直接复制）

```bash
cd "D:\ppt\_src\20261228-E6-2五方对比A1A2B2B3"
S=slidep; F=20261228-E6-2五方对比A1A2B2B3.pptx

# 预检（不写盘）
$S lint "$F" --dsl-file slides/n04_a2_scale_collapse.slide

# 备份 → 插页
cp "$F" "$F.bak_before_a2scale.pptx"
$S page insert-before "$F" --page-index 16 --dsl-file slides/n04_a2_scale_collapse.slide

# 批量改文字/页码（≤200 条/批，末尾必须 save_file）
$S edit call --file renumber.json

# 验收：导出结构 + 核验页数/页码/交叉引用/媒体
$S inspect "$F" --out ./_inspect_new
```

批量 JSON 形如：

```json
[
  {"replace_text_on_slide_page": {"file_path": "deck.pptx", "page_index": 0,
    "search": "共 36 页", "replace": "共 37 页"}},
  {"save_file": {"file_path": "deck.pptx"}}
]
```

回执要看 `results[i].status / applied / replacements`：
`"status":"no_change","replacements":0` 就是**没匹配上**（本次 15 条页码命令全部 no_change，就是 §3.2 那个错）。
`save_file` 的 `summary` 里有 `pages` 与 `media` 计数，可顺手确认页数与媒体没丢。

---

## 3. 高危坑（按代价排序）

### 3.1 ⚠️ `page replace` 会清掉该页已嵌入的视频与图片

本次实测：case3 视频页被 `replace` 一次，5 段视频全没了。
**规则**：
- 含视频/图片的页，**不要用 `replace`**；要改文字就用 `replace_text_on_slide_page`，要换视频用 `create_video` + `save_file`。
- 插新页用 `insert-before`（本次验证：插入后 85 mp4 + 85 jpg 全部完好）。
- 实在要 replace，先确认该页素材可重新生成，并在 replace 后立刻核验媒体数。

### 3.2 ⚠️ 增删页后，页码与交叉引用必须全量重编

页码是**硬编码文本**（如 `17 / 37`），不是域代码；交叉引用也是正文里的「第 N 页」。
本次插一页到 P17，需要改：封面阅读顺序、封面「共 36 页」、P2 的「见第 35 页」、以及 34 页页脚。

**做法（本次验证可行）**：
1. `slidep inspect` 导出，用正则 `\d+\s*/\s*36` 抓出**每页页码的真实字符串**；
2. 按「页码字符串」生成替换命令，**不要用 `page_index` 去推算页码**——
   `page_index` 从 0 开始，且插入点之后的映射会错位；本次第一版就因为把 `page_index` 当页码，15 条命令全部 `no_change`；
3. 每页只替换它自己的那个字符串（`"13 / 36"` 这类），避免 `"3 / 36"` 命中 `"13 / 36"`；
4. 跑完再 `inspect` 一遍，逐页断言「页码 = 页序 / 总页数」，并 grep 一遍 `第 \d+ 页` 交叉引用。

### 3.3 成品与工作稿两份文件会漂移

改完只改了 `_src` 里的工作稿时，`D:\ppt\` 的成品还是旧的（预览面板打开的正是成品）。
交付前 `cp` + `md5sum` 双份比对，别只看其中一份。

### 3.4 DSL 语法与文本坑

- 数组/对象字面量**漏逗号** → 运行时报 `Ye is not iterable`（报错信息与真实位置无关，逐段二分找）。
- `<Text>` 内可用 `<b>` / `<b style={{ color: '#D9534F' }}>` / `<br />`；
  **表格单元格是纯文本**，`<b>`、`&gt;`、`&lt;` 会原样显示（`SPEC.md` B.9.5）。
- 正文里避免字面 `<` / `&`；`>` 也尽量改写成「超过 / 高于」，省得被当成 JSX。
- `<Image style={{ width: N }}>` 的 width **不约束高度**，必须显式写 `height`。
- DSL 画布 1280×720、成品 960×540pt，**坐标 ×0.75 成立、字号不成立**；内容底 ≤ DSL 680、页脚顶 DSL 689（`SPEC.md` B.5）。

### 3.5 lint 回执里的 `page_index` 不能用来定位已有页

`slidep lint` 成功时返回的是**候选页**的位置（本次返回 `page_index: 36, slide_count: 1`），
与文稿真实页序无关。要定位已有页用 `inspect` 或 `edit call read_page_info`。

### 3.6 slidep 按路径缓存

改页序后再对同一路径 upsert 可能写出**空壳页**（`SPEC.md` B.9.7）。
改页序后先 `inspect` 确认页数与每页标题，再继续改。

---

## 4. 不截图，怎么验收

截图在 PPT 任务里是**明令禁止**的（skill 层禁令），也确实是低效返工的来源。本次全部靠文本回读验收：

1. **`slidep inspect <pptx> --out <dir>`** → `slides.md`：每页列出文本块及**坐标框**（左上/右下）。
   可核验：页数、标题、每页页码字符串、交叉引用、元素是否越界（右下 y ≤ 720）、新页内容是否真的写进去了。
2. **页码断言**：正则 `\d+ / \d+` 逐页比对「页序 / 总页数」。
3. **媒体核验**（zip）：
   ```python
   z = zipfile.ZipFile(deck); names = z.namelist()
   Counter(n.rsplit('.',1)[-1] for n in names if '/media/' in n)   # 期望 mp4 85 / jpg 85
   ```
   视频页是否每页 5 段：读 `ppt/slides/_rels/slideN.xml.rels` 统计 `video` 出现次数，
   并按 `ppt/presentation.xml` 的 `sldIdLst` 顺序映射到页序（**别按 slideN 的文件名数字当页序**）。
4. **lint** 写页前预检；`--visual` 可选，但视觉环境不可用时会降级为纯布局检查，不要依赖它兜底。

---

## 5. 内容与版式经验（面向领导 / 评审）

来自峰哥的当场反馈，比工具坑更值钱：

1. **编号含义必须当页解释**。原话：「P13 不够直观啊，领导会奇怪为什么要对比 A2 与 B3 呢，其他编号是什么呢」。
   做法：在对比页顶部放一排「编号定义卡」（每臂：名称 + 一句话配方 + 一句话结论），再放图表。
2. **表格不是堆数字**。原话：「这个表做得多好看，为何 PPT 里的表那么丑……我没看到精简的结论」。
   做法：表格加「谁更好」判定列 + 页面底部一条结论条；趋势用 `<Box>` 手工条形图 / 进度条，
   **不要用原生 `<Chart>`/`<Table>` 撑版面**（本次实测视觉臃肿，已全部改为手绘条形）。
3. **表格要覆盖全部臂**。原话：「这个表里没有 B4，补上吧」——缺一臂会被当场抓，宁可加列。
4. **页序按叙事走**。原话：「P4 应该放 P2 前面」——实验设计在结论之前；改页序后必须走 §3.2 全量重编。
5. **分析页三段式**：反直觉点 → 根因（带代码文件 / 口径依据）→ 结论条（下一步怎么办）。
   本次 P17「A2 透明根因」即此结构：先摆「A2 的 alpha 反而高于 A1」，再给尺度塌缩证据链，最后落到「覆盖缺口必须在几何阶段解决」。
6. **页脚别写太长**：页脚与页码是 `space-between` 两端，左文过长会压到页码（本次踩过，已缩短）。
7. **视频页**：同版式连续排布（本稿 17 页）、封面取首帧、每页五臂同一相机序列；
   若某例首帧本身模糊（本次 case3 源于无损 PNG 渲染本身，不是压缩或抽帧），在页面注明，别去反复重编码。
8. **一页一个判断句标题**，不用「概述 / 背景」；每页至少一处「所以呢」。

---

## 6. 备份与回滚

- 任何**结构性**改动（插页 / 删页 / 改页序 / 换配色）前先 `cp` 一份
  `deck.pptx.bak_before_<改动名>.pptx`；本次一稿积累了 10 份（`bak_before_17videos` / `bak_before_b4` / `bak_before_move_p4` …）。
- 改配色 / 批量替换这类「全文改动」，备份之外还要**逐页回读**（`SPEC.md` B.8：白底元素被误改成浅色是高发事故）。
- 视频与封面资产在 `assets/` 里留一份，页被 replace 清掉时可重新 `create_video`。

---

## 7. 交付清单

- [ ] 工作稿与 `D:\ppt\成品` 的 md5 一致
- [ ] `inspect` 页数 = 预期；每页页码 = 页序 / 总页数；交叉引用无旧页号
- [ ] 媒体计数与预期一致（mp4 / jpg / png），视频页每页段数正确
- [ ] 每页：标题下有 `#D6DCE5` 分隔线、页脚有数据来源与可信度标注、语义色 ≤ 3 种
- [ ] `DESIGN.md` 页表与实际页序一致（含新增页）
- [ ] 用 `present_files` 打开成品，并在回复里说明改了哪些页、哪些是新增、哪些是重编号

---

## 8. 基准对比 PPT 专章（hisilicon 谱系，20261210–20261223）

> 适用：多模型/多消融臂的渲染质量、规格、几何对比稿（三方 → 四方 → 五方 → 六方 → 再回五方）。
> 视频嵌入、CRF 编码、N 列坐标反解、FLOPs 表版式见 `hisilicon_bench/BENCHMARK_PLAYBOOK.md` §4；逐次踩坑见 `hisilicon_bench/EXPERIMENTS.md`。
> 本章只补「跨多次改稿沉淀下来、但上面没写」的部分。

### 8.1 一份对比稿的标准页结构（按叙事顺序）

| 页 | 内容 | 要点 |
|---|---|---|
| P01 封面 | 标题两行 + 英文副题 + 口径副标题 + 均值行 | 日期 = **交付当日**；臂的增减要改标题；bias/训练口径这类关键限定可单独加一行（如「scale_bias −5.5137 / opacity_bias +4.0」） |
| P02 口径页 | 三条铁律 + 评测视角 + 统计方法 + 新臂配方 | 只有一页，别多；臂数、分辨率列表、口径变化要跟着改 |
| P03 平均图 | PIL 1920×1080 整页插图（大数字卡 + 差值条） | 标题直接写结论（谁比谁 +多少 dB、n/N 胜、是否显著）；图片在外部生成后整页嵌入，不在 PPT 里画 |
| P04 逐例折线 | 34 例 PSNR 折线 + 均值虚线 | 颜色 + 线型 + 标记三重区分；图例均值与主表一致 |
| P05 规格/几何表 | FLOPs/时延/显存表；或新臂的几何闸门表 | 行序按演进时间；人工对照行放最后标灰；缺测写「不可测 / 未测」并脚注，绝不留空 |
| P06… 视频页 | 每例一页，一行 N 列（同一轨迹、每列名称在上 + PSNR + 视频在下） | 只放视频，不叠静态帧拼图；底部一行极差汇总；本页臂数变了，列宽/字号随之算 |
| 末页 结论 | 3–5 张结论卡 + 编号「口径限定」 | 数字全部从 stats 现算；归因 caveat（非同步数、多训、多变量）用红字；CI 跨零的写「统计持平」，不写「提升」 |

### 8.2 两条制作路线

| 路线 | 何时用 | 做法 |
|---|---|---|
| **A. slidep 原生页** | 从零新建、页数/页序会大改 | 见 §1–§3 |
| **B. 复制上一版 → python-pptx 原地改** | 版式不变、只换臂/数字/视频（本谱系 E7→E8→新位姿→40K 的实际主线） | `shutil.copyfile(src, out)` → 改文字 run → 换图片/媒体部件字节 → `prs.save(out)`。§4 的 slidep 会话外 401 时这条路也是唯一可行的；一次 40 页 800 MB 的稿约 20–30 s 保存 |

B 路线的安全改法：

- **文字**：整段改写用「保留首 run 格式、删其余 run」；跨 run 的子串替换（如 `E5 ` + `cascade` 分在两个 run）要先按字符区间映射再写回，否则会丢掉局部颜色/加粗。
- **图片**：改 `a:blip r:embed` 指向的图片部件 `_blob`（`slide.part.related_part(rid)._blob = png`），位置/尺寸不动。
- **视频**：`a:videoFile r:link` 与 `p14:media r:embed` 指向同一个 mp4 部件，两处 rId 都要换；海报帧另换 `a:blip` 的图片部件。`p:timing` 里按 `p:spTgt/@spid` 引用形状，删列/加列时要同步删/加 `p:video` 节点。
- **加视频**：`slide.shapes.add_movie(mp4, Pt(x), Pt(y), Pt(w), Pt(h), poster_frame_image=png, mime_type="video/mp4")`，python-pptx 会自己加 `p:timing` 节点。

### 8.3 B 路线的四个「python-pptx 不报错、PowerPoint 拒开/看不出」的坑

1. **shape id 撞车**：`add_movie` 自动取当前最大 id+1；深拷贝文本框时若沿用旧的 `max_id` 计数器，会撞号（实测 id=895 重复）→ PowerPoint 拒开整份文件。每批深拷贝前重新从 `spTree//p:cNvPr` 取最大 id。
2. **空 run**：删多余 `a:t` 只删文本节点，会留下 `<a:r><a:rPr/></a:r>`，是非法 XML → PowerPoint 拒开。要连 `a:r` 一起删。
3. **`wrap="none"` 文本框静默截断**：换文案超长时不会换行，直接被右侧卡片盖住（结论页卡片、规格页卡片标题都踩过）。换完必须用 PowerPoint COM 导出 PNG 目检这几页。
4. **版式体检用 PowerPoint COM**：`python-pptx` 打开成功 ≠ PowerPoint 能打开。验收脚本用 COM `Presentations.Open` → 遍历 `Slides`/`Shapes`，断言 `Left+Width ≤ SlideWidth+0.5`、`Top+Height ≤ SlideHeight+0.5`，并数 `Type=16` 的媒体形状数（应 = case 数 × 臂数）；`Slide.Export(png)` 抽查文字页与 case 页。slidep 的 screenshot 不画视频形状，不能用。

### 8.4 删臂 / 换臂的固定动作（以六列→五列为例）

1. 先按坐标（列中心 x）把每页的 N 组「3 个文本框 + 1 个视频」归列，结构不完整就停。
2. 删列 = 删 3 个 `p:sp` + 删 `p:pic` + 删 `p:timing` 里对应 `p:video`；保留列按新列宽重新居中，视频的 `a:off/a:ext` 同步改。
3. 新臂的文本框从保留列**深拷贝**（换 id / 文字 / 颜色），视频走 `add_movie`。
4. 底部「本页 PSNR 极差」和页标题里的「N 方 / N 个算法」都要重算；`cite` 页面里的「口径限定」编号条逐条改臂名。
5. 静态页（封面、口径、均值行、规格表、结论卡片）同步改：**每一处出现臂名/数字的地方都要搜一遍**（包括「B003/B004」「六个 arm」「六方中插轨迹视频」这类藏在长句里的）。

### 8.5 命名、版本与交付

- 文件名 = **交付当日日期** + 标题（`YYYYMMDD-…`）；日期写错要连封面日期一起改，并同步文档里的引用。
- 每次换臂/换口径**复制一份新文件**，旧稿保留（旧稿仍能回答旧问题）。
- 先出静态版（`--no-videos`，6 页左右）给评审看数字；视频页后补。视频渲染约 70 s/例/臂，五臂 × 34 例 ≈ 1.5 h；并发跑 26 号渲染不要超过 2 个（3 个并发时出现过单例失败）。
- 交付前跑：`slidep inspect`（A 路线）或 COM 体检（B 路线），确认页数、媒体数、无越界，再打开成品目检首页/规格页/结论页/case 页各一张。

### 8.6 叙述与口径纪律（比工具更重要）

- 一个臂 = 一个变量。多个变量同时变（E7 多训、B4 步数、E8 非同步数）必须就地标红 caveat，并用「同步数对照」替读者把结论框住。
- 跨分辨率、跨位姿、跨配比、跨数据集的数字**不要混算**；同一页出现的数字必须是同一口径；不同口径的对照另起一节并写明协议。
- 「谁是基准」写清楚：相对谁 + 多少、N/34 胜、CI 是否跨零；CI 跨零一律「统计持平」。
- 「不可测 / 未测 / 继承实测」都是合法值；空着或瞎填比标「未测」更糟。
- 每页至少回答一个「所以呢」：标题写判断句（「计算量：E8 只改训练侧，推理算力与 B003 完全相同」），结论条写下一步。
