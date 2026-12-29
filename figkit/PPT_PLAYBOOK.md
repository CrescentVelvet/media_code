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
