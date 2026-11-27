"""中文课程报告的版式与方法章节。数值章节由 build_report.py 从实验记录生成。"""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor

WIDTH = 16.4


def element(name, **attrs):
    item = OxmlElement("w:" + name)
    for name, value in attrs.items():
        item.set(qn("w:" + name), str(value))
    return item


def new_document():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(2.3), Cm(2.3)
    sec.top_margin, sec.bottom_margin, sec.footer_distance = Cm(2.25), Cm(2.1), Cm(.95)
    for name, size, family in [
        ("Normal", 11.5, "宋体"), ("Title", 26, "微软雅黑"),
        ("Heading 1", 20, "微软雅黑"), ("Heading 2", 13, "微软雅黑"),
        ("Caption", 10, "宋体"), ("Footer", 9, "微软雅黑")
    ]:
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size, style.font.color.rgb = Pt(size), RGBColor(0, 0, 0)
        style.font.bold = name in {"Title", "Heading 1", "Heading 2"}
        style.font.italic = False
        fonts = style.element.get_or_add_rPr().rFonts
        for attr in list(fonts.attrib):
            if attr.endswith("Theme"):
                del fonts.attrib[attr]
        fonts.set(qn("w:eastAsia"), family)
        pf = style.paragraph_format
        pf.space_after, pf.space_before = Pt(6), Pt(0)
        pf.line_spacing = 1.36 if name == "Normal" else 1.16
        if name == "Heading 2":
            pf.space_before = Pt(11)
        if name == "Title":
            border = style.element.find(".//" + qn("w:pBdr"))
            if border is not None:
                border.getparent().remove(border)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run("灵巧手底层控制　|　")
    footer.add_run()._r.append(element("fldChar", fldCharType="begin"))
    instruction = element("instrText")
    instruction.text = " PAGE "
    footer.add_run()._r.append(instruction)
    footer.add_run()._r.append(element("fldChar", fldCharType="end"))
    doc.core_properties.title = "基于 SuperMimic 的灵巧手底层控制"
    doc.core_properties.subject = "Wuji Hand 2 掌内转方块与转笔的训练及配对评估"
    doc.core_properties.author = ""
    return doc


def heading(doc, title, fresh=False):
    p = doc.add_heading(title, level=1)
    p.paragraph_format.page_break_before = fresh
    return p


def table(doc, headers, data, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment, t.autofit = WD_TABLE_ALIGNMENT.CENTER, False
    for col, width in zip(t.columns, widths):
        col.width = Cm(width)
    pr = t._tbl.tblPr
    borders = element("tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        borders.append(element(side, val="single", sz="4", color="D9D9D9"))
    pr.append(borders)
    margins = element("tblCellMar")
    for side, value in [("top", 65), ("bottom", 65), ("left", 115), ("right", 115)]:
        margins.append(element(side, w=value, type="dxa"))
    pr.append(margins)
    for i, values in enumerate([headers, *data]):
        row = t.rows[0] if i == 0 else t.add_row()
        row._tr.get_or_add_trPr().append(element("cantSplit"))
        for j, (cell, value) in enumerate(zip(row.cells, values)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(str(value))
            run.font.size, run.bold = Pt(10.25), i == 0
            if i == 0:
                cell._tc.get_or_add_tcPr().append(element("shd", fill="E2EBF0"))
    return t


def hyperlink(paragraph, label, url):
    rel_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = element("hyperlink")
    link.set(qn("r:id"), rel_id)
    run = element("r")
    props = element("rPr")
    props.append(element("color", val="254F69"))
    props.append(element("u", val="single"))
    run.append(props)
    txt = element("t")
    txt.text = label
    run.append(txt)
    link.append(run)
    paragraph._p.append(link)


def introduction(doc, abstract):
    doc.add_paragraph("基于 SuperMimic 的灵巧手底层控制", "Title")
    doc.add_paragraph("Wuji Hand 2 掌内转方块与转笔实验", "Heading 2")
    doc.add_heading("摘要", level=2)
    doc.add_paragraph(abstract)
    doc.add_heading("任务与动作接口", level=2)
    doc.add_paragraph("五根手指共有 20 个受控关节。腕部固定后，策略每 20 毫秒根据物体状态和控制目标输出一组动作。方块任务考查能否边维持抓握边转到指定姿态。转笔任务有参考轨迹，可以用相同的关节参考直接驱动手指，也可以让网络根据观测对其作修正。")
    table(doc, ["控制器", "策略的观测", "20 维动作的含义"], [
        ("方块", "连续三帧，共 207 维", "平滑后映射为绝对关节目标"),
        ("转笔", "当前参考与手物状态，155 维", "平滑后加到参考关节角的残差")
    ], [2.45, 6.55, 7.4])
    doc.add_heading("研究问题", level=2)
    doc.add_paragraph("能否仅用物理仿真数据训练出可用的手指策略？对于方块，直接比较训练前后的目标达成率。对于转笔，还要将策略与零残差对照，分辨参考轨迹本身提供的运动以及学习修正带来的收益。误差和提前掉落要同时观察，因为过早掉落会缩短误差统计的时间。")


def methods(doc):
    heading(doc, "从物理采样到策略更新", fresh=True)
    doc.add_heading("仿真怎样生成监督信号", level=2)
    doc.add_paragraph("当前策略在 MuJoCo Warp 中与物体交互。每个控制步都记录手指关节位置与速度、物体相对掌心的位置与旋转、物体速度、实际执行的关节目标，以及随后发生的接触和终止。训练批次同时从一般轨迹和临近失败的轨迹取样，使世界模型看到握持失稳时的状态。[1, 2]")
    doc.add_heading("世界模型怎样预测下一步", level=2)
    doc.add_paragraph("世界模型读取 58 维物理状态、当前执行目标和仿真上下文。前馈网络同时预测状态增量和接触概率。将预测增量积分成下一时刻状态，再把该状态送回同一网络，便可滚动预测多步。损失包含标准化状态差的均方误差和接触标签的二元交叉熵，用有效步掩码处理提前终止的轨迹。")
    doc.add_heading("奖励怎样反传到手指", level=2)
    doc.add_paragraph("策略网络（Actor）含宽度为 512、256、128 的三层隐层，经双曲正切输出动作。优化策略时，从经验缓冲中抽取实际起点，在世界模型内递推。对方块，奖励鼓励接近目标姿态、保持抓握和平滑控制。对笔，奖励鼓励手指、笔中心与笔轴端点接近参考，同时惩罚动作骤变、过大的驱动力矩和持续高负载。")
    doc.add_paragraph("用 sₜ 表示轨迹在第 t 步前的累计存活权重，γ 表示折扣因子。优化目标为各步 γᵗ sₜ rₜ 之和，再加展开末端的折扣存活权重乘以价值估计 V。世界模型的参数在这一步冻结，奖励对关节动作的导数仍能沿预测状态逐步回传到策略。随后用 λ 回报拟合价值网络（Critic），补充短时展开之外的收益。")
    doc.add_heading("两种动作怎样进入仿真", level=2)
    doc.add_paragraph("方块策略从关节角、目标跟踪误差、方块位置、姿态误差和动作历史提取信息。转笔策略另输入参考关节角、参考手部连杆位置和笔轴端点。相邻步对关节目标或残差做指数平滑，再驱动仿真中的位置执行器。两项任务独立更新权重，测试时各自重载对应策略。")


def sources(doc):
    doc.add_heading("资料与实现来源", level=2)
    for label, url in [
        ("[1] Liao Q. 等，SuperMimic，CoRL 2026，arXiv:2610.28480。", "https://arxiv.org/abs/2610.28480"),
        ("[2] CumulusAlpha，Dex-Supermimic，固定修订 2becb738。", "https://github.com/CumulusAlpha/Dex-Supermimic/tree/2becb7380fed86171056f9bf4338b2a6a0c14b01"),
        ("[3] Wuji Technology，Wuji MJLab 转笔参考数据，v2026.10.22。", "https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22")
    ]:
        p = doc.add_paragraph()
        hyperlink(p, label, url)
