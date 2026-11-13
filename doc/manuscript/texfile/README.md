# JASA LaTeX 手稿工程 (`doc/manuscript/texfile/`)

本目录基于 **JASA LaTeX v1.2** 官方模板初始化，用于编写并编译面向 *The Journal of the Acoustical Society of America (JASA)* 的论文手稿。

## 目录结构

```text
doc/manuscript/texfile/
├── main.tex            # 论文主文档入口（默认 [preprint] 审稿格式 + Author-Year 引用）
├── references.bib      # BibTeX 参考文献数据库（已预置核心水声测距文献条目）
├── figures/            # 论文插图目录（建议放置矢量 .pdf / .eps 或 .jpg，按 Figure1.pdf 等命名）
├── JASA.cls            # JASA v1.2 文档类
├── jasaauthyear2.bst   # Author-Year 参考文献样式（默认）
├── jasanum2.bst        # 数字编号参考文献样式（启用 NumberedRefs 选项时使用）
├── Makefile            # 编译与清理快捷命令
├── .latexmkrc          # latexmk 自动编译配置（pdflatex + bibtex）
└── reference/          # 原始 JASA 官方指南、示例模板与样式样例（仅供查阅）
```

## 编译与清理

在 `doc/manuscript/texfile/` 目录下执行：

```bash
# 编译生成 main.pdf（自动运行 pdflatex + bibtex）
make
# 或直接使用 latexmk
latexmk -pdf main.tex

# 清理中间辅助文件（保留 main.pdf）
make clean

# 彻底清理（含 main.pdf）
make distclean
```

如不使用 `make` / `latexmk`，也可按标准四步手动编译：

```bash
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

## 常用文档选项说明

在 `main.tex` 第一行 `\documentclass[...]{JASA}` 中按需切换：

- **投稿标准单栏双倍行距（Author-Year 引用）**：`\documentclass[preprint]{JASA}`
- **数字编号引用**：`\documentclass[preprint,NumberedRefs]{JASA}`（正文改用 `\cite{...}`）
- **修订追踪模式**：`\documentclass[preprint,trackchanges]{JASA}`（仅适用于 `preprint`）
- **双栏排版页数预估**：`\documentclass[reprint]{JASA}` 或 `\documentclass[reprint,TurnOnLineNumbers]{JASA}`

## 插图规范提示

1. JASA 仅允许 `.pdf`、`.ps`、`.eps` 或 `.jpg` 格式插图，最终投稿文件须命名为 `Figure1.pdf`、`Figure2.pdf` 等格式。
2. [../figure/](../figure/README.md) 中的 `.svg` 矢量结构图需先无损导出为矢量 `.pdf` 后放入 `figures/`，再通过 `\includegraphics` 引用。
3. 参考文献格式、表格规范与追踪修订用法请查阅 [`reference/JASA-TeXGuide.pdf`](reference/JASA-TeXGuide.pdf) 与 [`reference/ReferenceStyles.pdf`](reference/ReferenceStyles.pdf)。
