"""Generate the reusable 7-slide academic PPTX template: assets/template_remap.pptx."""

import sys
from pathlib import Path
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from slide_helpers import (  # noqa: E402
    AMBER, ATINT, BORDER, DIVIDER, INK, MUTED, NAVY, NTINT,
    ROSE, SLATE, TEAL, TTINT, WHITE,
    add_card, add_rect, add_rich_text, add_textbox,
    new_presentation, set_cell_border, set_notes, set_run_font,
    setup_closing_slide, setup_content_slide, setup_cover_slide, setup_toc_slide,
)

OUT_PATH = SCRIPT_DIR.parent / "assets" / "template_remap.pptx"


def add_image_placeholder(slide, x, y, w, h, label="图表或示意图占位区（300 DPI）"):
    add_rect(slide, x, y, w, h, fill=NTINT, line_color=BORDER, line_pt=0.8, rounded=True, radius=0.04)
    add_textbox(slide, x, y, w, h, label, size=11.5, color=MUTED, bold=False, align=PP_ALIGN.CENTER)


def build():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs = new_presentation()

    # Slide 1: Ultra-lean Cover
    s1 = setup_cover_slide(
        prs,
        "学术汇报主标题（示例）",
        "规范、克制的论文风格副标题（示例）",
    )
    set_notes(s1, "封面仅保留顶部蓝条、主标题与学术副标题；勿添加日期、单位徽章、数据标签或侧栏装饰。")

    # Slide 2: Clean TOC (NO bottom summary strip)
    s2 = setup_toc_slide(
        prs,
        [
            ("01", "研究背景与问题分析", "数据口径、样本划分与主要问题梳理", "03—04页"),
            ("02", "模型结构与方法设计", "核心流程、特征构建与参数约束", "05—06页"),
            ("03", "对比检验与结果分析", "多指标评估、空间分布与敏感性对比", "07—08页"),
            ("04", "主要结论与局限讨论", "核心结论、适用边界与后续方向", "09页"),
        ],
        page_num=2,
    )
    set_notes(s2, "目录标准字号：序号 30 pt、章节标题 23 pt、副标题 15.5 pt、页码范围 15 pt，行距 1.30 in；底部不放摘要条。")

    # Slide 3: 2-Card Comparison Layout
    s3 = setup_content_slide(
        prs,
        "双图对比页面标题",
        page_num=3,
        conclusion_segments=[
            ("在完整陈述句中仅突出", 13.5, INK, False),
            ("核心方法或关键结论", 13.5, NAVY, True),
            ("，不加任何冒号标签前缀。", 13.5, INK, False),
        ],
    )
    for x, badge, title, col, cap_segs in [
        (0.67, "1", "左侧图表标题", NAVY, [
            ("深板岩灰底色搭配单处 ", 11.8, SLATE, False),
            ("核心指标高亮", 11.8, NAVY, True),
            ("，保持清晰阅读焦点。", 11.8, SLATE, False),
        ]),
        (6.82, "2", "右侧图表标题", TEAL, [
            ("对风险或退化边界可使用 ", 11.8, SLATE, False),
            ("琥珀色局部强调", 11.8, AMBER, True),
            ("，区分正负信息。", 11.8, SLATE, False),
        ]),
    ]:
        add_card(s3, x, 1.44, 5.85, 4.52, badge=badge, title=title, role_color=col)
        add_image_placeholder(s3, x + 0.18, 2.04, 5.49, 3.24)
        add_rect(s3, x + 0.24, 5.36, 5.37, 0.012, fill=DIVIDER)
        add_rich_text(s3, x + 0.24, 5.44, 5.37, 0.42, cap_segs, align=PP_ALIGN.CENTER)
    set_notes(s3, "适用于两组同量纲图表或拆分后的大图面板对照；图片留白过多时应拆分为两页。")

    # Slide 4: 3-Card Layout
    s4 = setup_content_slide(
        prs,
        "三卡图文页面标题",
        page_num=4,
        conclusion_segments=[
            ("三张等高卡片分别呈现", 13.5, INK, False),
            ("独立机制或定量证据", 13.5, NAVY, True),
            ("，杜绝整段文字堆砌。", 13.5, INK, False),
        ],
    )
    for i, (badge, title, col, cap_segs) in enumerate([
        ("1", "机制或证据一", NAVY, [("用简洁短句归纳图内规律，突出 ", 11.8, SLATE, False), ("关键参数", 11.8, NAVY, True), ("。", 11.8, SLATE, False)]),
        ("2", "机制或证据二", TEAL, [("以示意图代替长文本，突出 ", 11.8, SLATE, False), ("核心差异", 11.8, NAVY, True), ("。", 11.8, SLATE, False)]),
        ("3", "机制或证据三", AMBER, [("必要时标注适用条件或 ", 11.8, SLATE, False), ("主要局限", 11.8, AMBER, True), ("。", 11.8, SLATE, False)]),
    ]):
        x = 0.67 + i * 4.08
        add_card(s4, x, 1.44, 3.84, 4.52, badge=badge, title=title, role_color=col)
        add_image_placeholder(s4, x + 0.16, 2.04, 3.52, 3.04, label="单图占位区")
        add_rect(s4, x + 0.22, 5.20, 3.40, 0.012, fill=DIVIDER)
        add_rich_text(s4, x + 0.20, 5.28, 3.44, 0.56, cap_segs, align=PP_ALIGN.CENTER, line_spacing=1.22)
    set_notes(s4, "适用于双视角机理页（如深度学习正则设计、大气可预报性依据）等需要 3 张独立图表的页面。")

    # Slide 5: 2x2 Visual Grid
    s5 = setup_content_slide(
        prs,
        "四面板图文页面标题",
        page_num=5,
        conclusion_segments=[
            ("四张紧凑卡片并行展示", 13.5, INK, False),
            ("输入问题诊断或四项对照维度", 13.5, NAVY, True),
            ("，兼顾信息量与可读性。", 13.5, INK, False),
        ],
    )
    grid = [
        (0.67, 1.38, "1", "维度一标题", NAVY, [("简短说明文字，仅高亮 ", 10.5, SLATE, False), ("关键量值", 10.5, NAVY, True), ("。", 10.5, SLATE, False)]),
        (6.82, 1.38, "2", "维度二标题", TEAL, [("简短说明文字，突出 ", 10.5, SLATE, False), ("空间特征", 10.5, NAVY, True), ("。", 10.5, SLATE, False)]),
        (0.67, 3.84, "3", "维度三标题", AMBER, [("简短说明文字，揭示 ", 10.5, SLATE, False), ("符号反转", 10.5, AMBER, True), ("。", 10.5, SLATE, False)]),
        (6.82, 3.84, "4", "维度四标题", ROSE, [("简短说明文字，概括 ", 10.5, SLATE, False), ("对比结论", 10.5, NAVY, True), ("。", 10.5, SLATE, False)]),
    ]
    for x, y, badge, title, col, cap_segs in grid:
        add_card(s5, x, y, 5.85, 2.28, badge=badge, title=title, role_color=col)
        add_image_placeholder(s5, x + 0.16, y + 0.50, 5.53, 1.34, label="紧凑图表占位区")
        add_rich_text(s5, x + 0.18, y + 1.88, 5.49, 0.34, cap_segs, align=PP_ALIGN.LEFT)
    set_notes(s5, "若原始四面板图字号偏小，请拆分到两页双图对比布局（第 3 页样式），切勿硬塞单页。")

    # Slide 6: Dual-Perspective Conclusion Matrix Table
    s6 = setup_content_slide(
        prs,
        "结论矩阵表格标题",
        page_num=6,
        conclusion_segments=[
            ("全文核心贡献在于实现", 13.5, INK, False),
            ("模型结构与物理机制对齐", 13.5, NAVY, True),
            ("，并在样本外验证中明确适用边界。", 13.5, INK, False),
        ],
    )
    tbl_shape = s6.shapes.add_table(5, 3, Inches(0.67), Inches(1.48), Inches(12.00), Inches(4.42))
    tbl = tbl_shape.table
    for ci, w_ in enumerate([2.20, 4.90, 4.90]):
        tbl.columns[ci].width = Inches(w_)
    rows = [
        ("分析维度", "方法/模型视角", "领域/物理视角"),
        ("维度一", [("用深板岩灰表述要点，突出 ", False, SLATE), ("关键设计", True, NAVY), ("。", False, SLATE)],
         [("对应物理约束与 ", False, SLATE), ("可解释依据", True, NAVY), ("。", False, SLATE)]),
        ("维度二", [("用直观语言替代 ", False, SLATE), ("生僻数值罗列", True, NAVY), ("。", False, SLATE)],
         [("说明空间尺度或 ", False, SLATE), ("信号结构特征", True, NAVY), ("。", False, SLATE)]),
        ("维度三", [("概括正则策略与 ", False, SLATE), ("训练稳定性", True, NAVY), ("。", False, SLATE)],
         [("解释季节差异或 ", False, SLATE), ("抗噪机制", True, NAVY), ("。", False, SLATE)]),
        ("维度四", [("报告样本外验证与 ", False, SLATE), ("统计稳健性", True, NAVY), ("。", False, SLATE)],
         [("客观披露 ", False, SLATE), ("分布外局限边界", True, AMBER), ("。", False, SLATE)]),
    ]
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = Inches(0.66 if ri == 0 else 0.94)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.18)
            cell.margin_right = Inches(0.18)
            cell.margin_top = Inches(0.08)
            cell.margin_bottom = Inches(0.08)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = TEAL if ci == 1 else NAVY
            else:
                cell.fill.fore_color.rgb = WHITE if ri % 2 == 1 else NTINT
            set_cell_border(cell, "CBD5E1", "6350")
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if (ri == 0 or ci == 0) else PP_ALIGN.LEFT
            if isinstance(val, list):
                for txt, bld, col in val:
                    r = p.add_run()
                    r.text = txt
                    set_run_font(r, 12.5, color=col, bold=bld)
            else:
                r = p.add_run()
                r.text = val
                set_run_font(r, 13.0 if ri == 0 else 12.5,
                             color=WHITE if ri == 0 else NAVY, bold=True)
    set_notes(s6, "所有多文字表格单元格统一采用深板岩灰 #334155 + 每格最多 1 处核心高亮。")

    # Slide 7: Ultra-lean Closing
    s7 = setup_closing_slide(prs)
    set_notes(s7, "封底仅保留顶部蓝条、感谢聆听与敬请各位专家批评指正。")

    prs.save(str(OUT_PATH))
    print(f"Saved template: {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build()
