from pathlib import Path
import csv

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "工业视觉异常检测EI范式课程论文.docx"


def set_run_font(run, east="宋体", west="Times New Roman", size=None, bold=None, color=None):
    run.font.name = west
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east)
    run._element.rPr.rFonts.set(qn("w:ascii"), west)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), west)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def set_para(p, align=None, first_line=True, before=0, after=6, line=20):
    fmt = p.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing = Pt(line)
    if first_line:
        fmt.first_line_indent = Pt(28)
    else:
        fmt.first_line_indent = None
    if align is not None:
        p.alignment = align


def add_para(doc, text="", bold_prefix=None):
    p = doc.add_paragraph()
    set_para(p)
    if bold_prefix and text.startswith(bold_prefix):
        r = p.add_run(bold_prefix)
        set_run_font(r, size=14, bold=True)
        r2 = p.add_run(text[len(bold_prefix):])
        set_run_font(r2, size=14)
    else:
        r = p.add_run(text)
        set_run_font(r, size=14)
    return p


def add_center(doc, text, size=14, bold=False, after=6):
    p = doc.add_paragraph()
    set_para(p, WD_ALIGN_PARAGRAPH.CENTER, first_line=False, after=after)
    r = p.add_run(text)
    set_run_font(r, size=size, bold=bold)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    set_para(p, WD_ALIGN_PARAGRAPH.CENTER if level == 1 else WD_ALIGN_PARAGRAPH.LEFT,
             first_line=False, before=12 if level == 1 else 8, after=8 if level == 1 else 6, line=20)
    r = p.add_run(text)
    if level == 1:
        set_run_font(r, size=16, bold=True, color="1F4D78")
    elif level == 2:
        set_run_font(r, size=14, bold=True, color="2E74B5")
    else:
        set_run_font(r, size=14, bold=True, color="1F4D78")
    return p


def cell_text(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5):
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = Pt(15)
    p.text = ""
    r = p.add_run(str(text))
    set_run_font(r, size=size, bold=bold)


def shade_cell(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, v in [("top", top), ("start", start), ("bottom", bottom), ("end", end)]:
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def set_table_widths(table, widths_cm):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for row in table.rows:
        for idx, width in enumerate(widths_cm):
            row.cells[idx].width = Cm(width)
            set_cell_margins(row.cells[idx])


def add_table(doc, caption, headers, rows, widths_cm):
    add_center(doc, caption, bold=True, after=3)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    set_table_widths(table, widths_cm)
    for i, h in enumerate(headers):
        shade_cell(table.rows[0].cells[i], "F2F4F7")
        cell_text(table.rows[0].cells[i], h, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if len(str(val)) > 18 else WD_ALIGN_PARAGRAPH.CENTER
            cell_text(cells[i], val, align=align, size=10)
    p = doc.add_paragraph()
    set_para(p, first_line=False, after=8)
    return table


def add_figure(doc, image_path, caption, width_cm=14.8):
    p = doc.add_paragraph()
    set_para(p, WD_ALIGN_PARAGRAPH.CENTER, first_line=False, after=3)
    r = p.add_run()
    r.add_picture(str(image_path), width=Cm(width_cm))
    add_center(doc, caption, bold=True, after=8)


def add_refs(doc):
    refs = [
        "Bergmann P, Fauser M, Sattlegger D, et al. MVTec AD: A comprehensive real-world dataset for unsupervised anomaly detection[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2019: 9592-9600.",
        "He K, Zhang X, Ren S, et al. Deep residual learning for image recognition[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition. 2016: 770-778.",
        "Chen T, Kornblith S, Norouzi M, et al. A simple framework for contrastive learning of visual representations[C]//International Conference on Machine Learning. 2020: 1597-1607.",
        "Chen X, Xie S, He K. An empirical study of training self-supervised vision transformers[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2021: 9640-9649.",
        "Ruff L, Vandermeulen R, Goernitz N, et al. Deep one-class classification[C]//International Conference on Machine Learning. 2018: 4393-4402.",
        "Defard T, Setkov A, Loesch A, et al. PaDiM: A patch distribution modeling framework for anomaly detection and localization[C]//International Conference on Pattern Recognition. 2021: 475-489.",
        "Roth K, Pemula L, Zepeda J, et al. Towards total recall in industrial anomaly detection[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022: 14318-14328.",
        "Zavrtanik V, Kristan M, Skocaj D. DRAEM: A discriminatively trained reconstruction embedding for surface anomaly detection[C]//Proceedings of the IEEE/CVF International Conference on Computer Vision. 2021: 8330-8339.",
        "Wang G, Han S, Ding E, et al. Student-teacher feature pyramid matching for anomaly detection[J]. British Machine Vision Conference, 2021.",
        "Liu Z, Zhou Y, Xu Y, et al. SimpleNet: A simple network for image anomaly detection and localization[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 20402-20411.",
        "Batzner K, Heckler L, Koenig R. EfficientAD: Accurate visual anomaly detection at millisecond-level latencies[C]//Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision. 2024: 128-138.",
        "Jeong J, Zou Y, Kim T, et al. WinCLIP: Zero-/few-shot anomaly classification and segmentation[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 19606-19616.",
        "Zhou Q, Pang G, Tian Y, et al. AnomalyCLIP: Object-agnostic prompt learning for zero-shot anomaly detection[C]//International Conference on Learning Representations. 2024.",
        "Wang C, Zhu W, Gao B B, et al. Real-IAD: A real-world multi-view dataset for benchmarking versatile industrial anomaly detection[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2024: 22883-22892.",
        "Reiss T, Cohen N, Bergman L, et al. PANDA: Adapting pretrained features for anomaly detection and segmentation[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2021: 2806-2814.",
    ]
    for i, ref in enumerate(refs, 1):
        p = doc.add_paragraph()
        set_para(p, first_line=False, after=3, line=18)
        r = p.add_run(f"[{i}] {ref}")
        set_run_font(r, size=10.5)


def main():
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.8)
    sec.right_margin = Cm(2.8)
    sec.header_distance = Cm(1.25)
    sec.footer_distance = Cm(1.25)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(14)

    add_center(doc, "基于多尺度自监督表征学习的工业视觉异常检测方法研究与实现", size=20, bold=True, after=10)
    add_center(doc, "（学号：________  姓名：________  班级：________）", size=12, after=14)

    abs_text = (
        "摘要：针对工业视觉质检中异常样本稀缺、缺陷形态多样、微小局部异常难以稳定定位等问题，"
        "本文构建一种面向 MVTec AD 数据集的多尺度自监督工业异常检测方法。该方法以 ResNet50 为骨干网络，"
        "采用 MoCo v3 对正常样本进行对比表征学习，并引入 SimCLR 与监督 ResNet50 作为对照基线；检测阶段通过 Faiss "
        "建立正常样本特征库，利用 KNN 近邻相似度计算图像级异常分数；定位阶段从 layer1、layer2、layer3 抽取空间特征，"
        "经统一池化和拼接后生成多尺度异常热力图。实验选取 bottle、cable、metal_nut、capsule、tile 和 hazelnut 六类工业对象，"
        "统一输入尺寸为 224×224，采用 AUROC、AP 和 Best-F1 进行评价。结果表明，监督基线在六类平均 AUROC、AP 和 F1 上分别达到 "
        "0.9109、0.9653 和 0.9457；自监督方法中 SimCLR 平均 AUROC 为 0.7944，MoCo v3 平均 AUROC 为 0.7792。"
        "虽然监督模型在当前划分下具有更高图像级判别能力，但 MoCo v3+KNN 不依赖异常标签，能够形成可解释的局部异常热力图，"
        "对仅正常样本可用的冷启动工业质检场景具有较强应用价值。"
    )
    add_para(doc, abs_text)
    kw = doc.add_paragraph()
    set_para(kw, first_line=False)
    r = kw.add_run("关键词：")
    set_run_font(r, size=14, bold=True)
    r = kw.add_run("工业视觉；异常检测；MVTec AD；MoCo v3；KNN；多尺度特征")
    set_run_font(r, size=14)

    add_heading(doc, "1 绪论", 1)
    add_heading(doc, "1.1 研究背景与意义", 2)
    add_para(doc, "工业视觉检测是智能制造质量控制的重要环节，其目标是在生产线上及时识别划痕、污染、破损、形变等质量缺陷。与自然图像分类任务不同，工业缺陷往往呈现低频发生、形态不确定、类别边界模糊和标注成本高等特点。实际生产中，正常样本易于积累，而异常样本数量少且类型不断变化，导致传统监督分类模型难以覆盖全部缺陷模式。因此，基于正常样本建模的异常检测方法逐渐成为工业质检中的重要技术路线。")
    add_para(doc, "MVTec AD 是工业视觉异常检测领域具有代表性的公开数据集，涵盖纹理类和实体零件类对象，提供图像级异常标签与像素级缺陷掩码。结合该数据集开展研究，不仅能够验证模型对不同材质、形状和纹理的适应能力，还能为真实工业场景中的小样本冷启动检测提供可复现参考。本文围绕“正常分布表征学习”和“局部异常可视化定位”两个关键问题展开研究，具有一定理论意义和工程实践价值。")
    add_heading(doc, "1.2 国内外研究现状", 2)
    add_para(doc, "现有工业异常检测方法大体可分为重建式、嵌入式、知识蒸馏式和视觉语言模型迁移式四类。重建式方法通过自编码器或生成模型学习正常样本重建能力，异常区域因难以被准确重建而产生较大误差；嵌入式方法利用预训练 CNN 或自监督网络提取特征，再通过一类分类、密度估计或近邻检索识别偏离正常分布的样本；知识蒸馏方法借助教师网络与学生网络之间的特征差异定位异常；近年来，WinCLIP、AnomalyCLIP 等方法进一步探索了大规模视觉语言模型在零样本异常检测中的迁移能力。")
    add_para(doc, "从研究趋势看，PatchCore、PaDiM、SimpleNet 和 EfficientAD 等方法在 MVTec AD 上取得较高性能，说明局部特征库、特征分布建模和轻量化推理是当前工业异常检测的重要方向。同时，Real-IAD 等新数据集指出传统基准逐渐出现性能饱和问题，未来方法需要更加关注多视角、复杂光照、逻辑异常和真实产线泛化能力。")
    add_heading(doc, "1.3 现有研究存在的问题", 2)
    for t in [
        "异常样本稀缺导致监督学习难以稳定训练，且模型容易过度依赖已知异常类型。",
        "仅使用全局平均池化特征时，小划痕、污染点和局部纹理破坏容易被整体语义特征稀释。",
        "不同工业类别的外观差异明显，统一模型需要兼顾实体零件轮廓与纹理表面细节。",
        "高性能方法往往需要较复杂的特征库或蒸馏结构，推理成本、内存占用和部署复杂度仍需权衡。",
    ]:
        add_para(doc, t)
    add_heading(doc, "1.4 本文研究内容与创新点", 2)
    add_para(doc, "本文基于项目代码与实验结果，完成以下研究工作：")
    for t in [
        "构建 ResNet50+MoCo v3 的自监督表征学习框架，在仅使用正常训练样本的条件下学习工业对象正常分布。",
        "设计全局特征 KNN 异常评分模块，以正常样本特征库为参照，通过平均近邻相似度计算图像级异常分数。",
        "引入多尺度空间特征 KNN 热力图模块，融合 ResNet50 中浅层、中层和高层特征，提高对局部缺陷区域的可解释定位能力。",
        "设置 SimCLR 与监督 ResNet50 基线，在六个 MVTec AD 类别上对 AUROC、AP 和 Best-F1 进行统一比较，并结合 t-SNE 与热力图展开分析。",
    ]:
        add_para(doc, t)
    add_heading(doc, "1.5 论文组织结构", 2)
    add_para(doc, "第2章介绍工业视觉异常检测、自监督对比学习、KNN 检测和评价指标等基础理论；第3章给出方法总体框架与核心模块设计；第4章说明实验环境、数据集、参数和对比设置；第5章展示实验结果和可视化效果；第6章讨论结果成因、局限性与适用边界；第7章总结全文并提出未来研究方向；第8章列出参考文献。")

    add_heading(doc, "2 相关技术和理论基础", 1)
    add_heading(doc, "2.1 工业视觉异常检测任务定义", 2)
    add_para(doc, "给定训练集 Dtrain={xi}，其中样本均来自正常类别，异常检测任务需要学习正常图像分布 p(x|normal)，并在测试阶段为输入图像 x 输出异常分数 s(x)。若 s(x) 高于阈值，则判定为异常；若进一步需要定位缺陷区域，则输出与原图空间对应的异常热力图 A(x)。该任务与常规分类的区别在于训练阶段通常缺少异常样本，模型必须以“正常性建模”方式识别未知偏离。")
    add_heading(doc, "2.2 自监督对比学习", 2)
    add_para(doc, "自监督对比学习通过同一样本的不同增强视图构造正样本对，将其他样本视为负样本，使模型在无人工标签条件下学习具有判别性的视觉表征。SimCLR 使用 NT-Xent 损失直接在一个批次内比较样本；MoCo v3 引入动量编码器，使目标分支参数以指数滑动平均方式更新，从而在中小规模数据上提供更稳定的对比目标。对工业正常样本而言，对比学习能够促使同一产品在轻微光照、裁剪和颜色扰动下保持特征一致，有利于形成紧凑的正常表征空间。")
    add_center(doc, "L = - log exp(sim(zi,zj)/tau) / Σk exp(sim(zi,zk)/tau)    （式2.1）", size=12, after=4)
    add_para(doc, "式中 zi 和 zj 表示同一样本不同增强视图的投影特征，sim(·) 表示余弦相似度，tau 为温度系数。该损失通过拉近正样本、推远负样本，使正常样本特征在语义空间中形成可检索结构。")
    add_heading(doc, "2.3 KNN 异常评分与多尺度空间特征", 2)
    add_para(doc, "KNN 检测器将训练集正常样本特征作为记忆库。测试时，模型先对待测图像提取特征，再检索最相近的 k 个正常特征，若平均相似度较低，则说明该样本偏离正常分布。本文采用 L2 归一化后的内积近似余弦相似度，异常分数定义如下：")
    add_center(doc, "s(x) = 1 - (1/k) Σi=1..k cos(f(x), ni)    （式2.2）", size=12, after=4)
    add_para(doc, "其中 f(x) 为待测图像特征，ni 为最近邻正常特征。为避免全局特征掩盖局部缺陷，本文进一步从 ResNet50 的 layer1、layer2 和 layer3 提取空间特征，并统一池化到 16×16 后拼接为 1792 维空间特征，在每个空间位置执行 KNN 检索，最终获得异常热力图。")
    add_heading(doc, "2.4 评价指标", 2)
    add_para(doc, "本文采用 AUROC、AP 和 Best-F1 三类图像级指标。AUROC 衡量不同阈值下真阳性率与假阳性率的整体权衡，适合类别比例不均衡的异常检测任务；AP 反映精确率-召回率曲线下的平均表现，对异常样本识别质量更敏感；Best-F1 表示在多个阈值中取得的最高 F1 值，用于衡量实际二分类判定时精确率与召回率的平衡。")

    add_heading(doc, "3 系统分析与总体设计", 1)
    add_heading(doc, "3.1 可行性与需求分析", 2)
    add_para(doc, "数据可行性方面，MVTec AD 提供多类别工业图像和像素级标注，适合异常检测与定位研究；技术可行性方面，项目已基于 PyTorch、Faiss、OpenCV 和 scikit-learn 完成训练、评估和可视化流程；应用需求方面，系统应能够在仅有正常样本的情况下输出图像级异常分数，并通过热力图辅助定位缺陷区域。")
    add_figure(doc, ROOT / "数据流图（终）.png", "图1 工业异常检测系统数据流图", width_cm=10.2)
    add_heading(doc, "3.2 方法整体框架", 2)
    add_para(doc, "本文方法包含训练、特征建库、异常评分和可视化定位四个阶段。训练阶段对正常样本构造双视图增强，输入 MoCo v3 或 SimCLR 网络学习正常表征；建库阶段提取正常训练样本特征，并使用 Faiss 建立检索索引；测试阶段计算待测图像与正常特征库的近邻相似度，得到图像级异常分数；定位阶段通过多尺度空间特征生成异常热力图。")
    add_figure(doc, ROOT / "模型结构图.png", "图2 ResNet50-MoCo v3 与多尺度 KNN 异常检测模型结构", width_cm=15.8)
    add_heading(doc, "3.3 核心模块设计", 2)
    add_para(doc, "MoCo v3 表征学习模块采用 ResNet50 作为查询编码器和动量编码器，输出 2048 维全局特征。查询分支使用 2048→4096→4096→256 的投影头和 256→4096→256 的预测头，动量分支通过 EMA 机制更新参数，动量系数从 0.996 逐步增加到 1.0。该设计能够在单类别正常样本较少时缓解目标表征震荡问题。")
    add_para(doc, "KNN 异常评分模块使用 Faiss IndexFlatIP 存储归一化后的正常特征。测试样本同样经归一化处理后检索最近 k=5 个正常样本，取平均相似度并转换为异常分数。该模块不引入额外可训练参数，具有实现简单、可解释性强和适合冷启动场景的特点。")
    add_para(doc, "多尺度热力图模块在 ResNet50 中注册 hook，分别捕获 layer1、layer2、layer3 的空间特征图，经 adaptive average pooling 统一到 16×16 后按通道拼接，形成 (B,1792,16,16) 的空间特征张量。每个空间位置都与正常空间特征库进行 KNN 匹配，得到局部异常分数，再上采样和高斯平滑到原图尺寸，形成可视化热力图。")
    add_table(doc, "表1 算法模块选型依据", ["候选方法", "任务作用", "选择情况", "原因"], [
        ["ResNet50", "视觉骨干", "采用", "对局部纹理、边缘和形状结构建模稳定"],
        ["MoCo v3", "主自监督方法", "采用", "动量编码器提高中小样本训练稳定性"],
        ["SimCLR", "自监督对照", "采用", "结构简单，可检验对比学习基线表现"],
        ["KNN Detector", "异常评分", "采用", "无需异常标签，与正常特征库匹配自然"],
        ["多尺度空间 KNN", "异常定位", "采用", "提升小缺陷和局部纹理异常的可解释性"],
    ], [3.0, 3.2, 2.2, 7.0])
    add_heading(doc, "3.4 方法优势总结", 2)
    add_para(doc, "本文方法的优势主要体现在三方面：第一，训练阶段仅依赖正常样本，符合真实工业场景中异常样本难以收集的客观条件；第二，检测阶段采用非参数近邻匹配，不需要重新训练分类头即可完成异常评分；第三，多尺度空间特征热力图能够从局部区域解释异常来源，为质检人员复核和工艺溯因提供辅助信息。")

    add_heading(doc, "4 实验设置", 1)
    add_heading(doc, "4.1 实验环境", 2)
    add_para(doc, "项目在 Windows 环境下使用 Python 语言实现，核心依赖包括 PyTorch、torchvision、NumPy、Pandas、scikit-learn、OpenCV、Faiss 和 Matplotlib。由于原始项目未记录具体 GPU 型号，本文实验环境描述以代码依赖和可复现配置为主，硬件环境可根据实际运行设备补充。")
    add_heading(doc, "4.2 数据集与预处理", 2)
    add_para(doc, "实验数据来自 MVTec AD 数据集。该数据集共包含 15 个工业类别、5354 张图像，其中训练集主要为正常样本，测试集包含正常与异常样本，并提供缺陷区域掩码。项目选取 bottle、cable、metal_nut、capsule、tile、hazelnut 六个类别开展实验，兼具实体零件和纹理目标。输入图像统一缩放到 224×224，并采用 ImageNet 均值和标准差进行标准化。训练阶段使用随机裁剪、翻转、颜色扰动、灰度化、高斯模糊和小角度旋转等保守增强，测试阶段只进行确定性预处理。")
    add_heading(doc, "4.3 对比实验设置", 2)
    add_para(doc, "本文设置三组主要对比：MoCo v3+KNN、SimCLR+KNN 和监督 ResNet50 基线。其中 MoCo v3 和 SimCLR 均以正常样本自监督训练，再通过正常特征库进行 KNN 异常评分；监督基线使用 ResNet50 和全连接分类头构造参考上限，用于观察在存在标签监督时的判别能力差异。所有方法使用相同输入尺寸、类别划分和评价指标。")
    add_table(doc, "表2 主要实验设计", ["实验", "实验内容", "控制变量", "观测指标"], [
        ["E1", "MoCo v3 + 全局特征 KNN", "输入尺寸、类别和评估流程固定", "AUROC、AP、F1"],
        ["E2", "SimCLR + 全局特征 KNN", "仅替换自监督框架", "AUROC、AP、F1"],
        ["E3", "Supervised ResNet50", "统一输入与评价方式", "AUROC、AP、F1"],
        ["A1", "多尺度空间热力图", "主干固定，替换空间匹配方式", "热力图可解释性"],
    ], [2.0, 5.0, 4.3, 4.0])
    add_heading(doc, "4.4 参数设置", 2)
    add_para(doc, "主要超参数如下：训练轮数 300，批次大小 32，学习率 1.5e-4，权重衰减 0.1，warmup 轮数 10，随机种子 42，输入尺寸 224，KNN 近邻数 k=5，AMP 混合精度开启。MoCo v3 温度系数为 0.2，投影维度为 256，投影头隐藏维度为 4096，预测头隐藏维度为 4096；SimCLR 温度系数为 0.5，投影维度为 128，隐藏维度为 512；监督基线训练 50 轮，学习率为 1e-3。")

    add_heading(doc, "5 实验结果与分析", 1)
    add_heading(doc, "5.1 整体性能对比结果", 2)
    rows = []
    with open(ROOT / "output/results/auc_comparison_v2.csv", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append([row["类别"], row["MoCo v3 AUC"], row["SimCLR AUC"], row["Supervised AUC"], row["MoCo v3 AP"], row["SimCLR AP"], row["Supervised AP"], row["MoCo v3 F1"], row["SimCLR F1"], row["Supervised F1"]])
    add_table(doc, "表3 六类工业对象异常检测性能对比", ["类别", "MoCo AUC", "SimCLR AUC", "Sup AUC", "MoCo AP", "SimCLR AP", "Sup AP", "MoCo F1", "SimCLR F1", "Sup F1"], rows, [1.6, 1.55, 1.65, 1.55, 1.55, 1.65, 1.55, 1.55, 1.65, 1.55])
    add_para(doc, "表3显示，监督基线在平均 AUROC、AP 和 F1 上分别达到 0.9109、0.9653 和 0.9457，整体优于两种自监督方法。自监督方法中，SimCLR 的平均 AUROC 为 0.7944，略高于 MoCo v3 的 0.7792；但在 AP 与 F1 上，二者差异较小，说明二者都能够在正常样本表征空间中捕捉一定异常偏离。不同类别之间差异明显：bottle 和 hazelnut 较易检测，而 cable、capsule 等类别受多结构、多缺陷形态影响更大。")
    add_figure(doc, ROOT / "output/figures/auc_comparison_v2.png", "图3 三种方法在六类 MVTec AD 对象上的 AUROC 对比", width_cm=15.8)
    add_heading(doc, "5.2 特征空间可视化结果", 2)
    add_para(doc, "t-SNE 可视化用于观察正常样本与异常样本在低维空间中的分布关系。以 bottle 类为例，MoCo v3 学到的特征能够在一定程度上区分正常与异常样本，但边界仍存在交叠，说明仅依赖全局平均池化特征时，局部细微缺陷可能与正常样本共享相近语义表征。")
    add_figure(doc, ROOT / "output/figures/bottle_tsne.png", "图4 bottle 类 MoCo v3 特征 t-SNE 可视化", width_cm=13.5)
    add_heading(doc, "5.3 异常热力图可视化结果", 2)
    add_para(doc, "多尺度空间 KNN 热力图用于解释模型关注的异常区域。图5展示了 bottle 类样本的 MoCo v3 热力图结果，可以看到热力图能够在局部区域形成较明显响应，为缺陷定位提供直观依据。相比单一图像级分数，热力图更适合工业质检中的人工复核和缺陷追踪。")
    add_figure(doc, ROOT / "output/figures/bottle_moco_v3_heatmaps.png", "图5 bottle 类 MoCo v3 多尺度异常热力图示例", width_cm=10.5)
    add_para(doc, "为了比较自监督框架差异，图6展示了 cable 类 SimCLR 热力图。该类包含多根线缆与复杂结构，局部位置之间的正常变化较大，容易造成误检或漏检。热力图结果说明，空间特征分支虽能提升可解释性，但对复杂结构类别仍需要更精细的局部对齐和类别自适应阈值策略。")
    add_figure(doc, ROOT / "output/figures/cable_simclr_heatmaps.png", "图6 cable 类 SimCLR 异常热力图示例", width_cm=10.5)

    add_heading(doc, "6 讨论", 1)
    add_heading(doc, "6.1 结果优势原因分析", 2)
    add_para(doc, "监督基线取得最高平均 AUROC 的主要原因在于其直接利用了标签监督，能够学习更明确的类间判别边界。对于 bottle、tile 和 hazelnut 等异常形态较清晰的类别，监督信号使模型更容易将异常样本推离正常样本中心。相比之下，自监督方法只利用正常样本的多视图一致性，目标是学习稳定表征而非直接优化异常分类边界，因此在图像级指标上低于监督基线是合理结果。")
    add_para(doc, "MoCo v3 与 SimCLR 的差异表明，动量编码器并不必然在所有工业类别上带来更高 AUC。当前项目中每个类别独立训练，样本量有限且增强策略较保守，MoCo v3 可能更强调正常样本内部一致性，而 SimCLR 在部分类别上形成了更适合近邻检索的分布。但 MoCo v3 在多尺度热力图模块中仍具有较好的解释价值，特别适合与空间特征库结合。")
    add_heading(doc, "6.2 局限性分析", 2)
    add_para(doc, "本文仍存在以下局限：第一，实验仅覆盖 MVTec AD 中六个类别，尚未验证全部 15 类对象和其他工业数据集；第二，图像级评估较完整，但像素级定位尚未补充 Pixel-AUROC、PRO 等定量指标；第三，自监督训练未进行多随机种子重复实验，结果稳定性仍需进一步统计；第四，空间特征库需要存储大量局部特征，类别规模扩大后可能带来内存压力。")
    add_heading(doc, "6.3 适用性与应用边界", 2)
    add_para(doc, "本文方法适用于训练阶段异常样本稀缺、产品外观较稳定、需要同时获得异常分数和可视化定位的工业质检场景。对于高反光表面、强姿态变化、逻辑异常或多部件组合错误，仅依靠局部纹理近邻匹配可能不足，需要引入全局结构建模、模板对齐或视觉语言先验。实际部署时还需结合产线节拍、相机光照稳定性和误检容忍度设置类别自适应阈值。")

    add_heading(doc, "7 总结与展望", 1)
    add_heading(doc, "7.1 全文工作总结", 2)
    add_para(doc, "本文围绕工业视觉异常检测中的异常样本稀缺和局部缺陷定位问题，构建了 ResNet50+MoCo v3 自监督表征学习、KNN 正常特征库检索和多尺度空间热力图相结合的检测框架，并与 SimCLR 和监督 ResNet50 基线进行了系统比较。实验结果表明，监督基线在当前数据划分下具有更高图像级性能；自监督 KNN 方法虽然平均 AUC 较低，但具备无需异常标签、可解释性较好和冷启动适配性强的优势。")
    add_heading(doc, "7.2 未来研究展望", 2)
    add_para(doc, "后续工作可从四个方向继续优化：一是补充全部 MVTec AD 类别及 Real-IAD、VisA 等更复杂数据集验证泛化能力；二是引入 PatchCore 式代表性采样或 EfficientAD 式轻量蒸馏结构，降低空间特征库成本；三是增加 Pixel-AUROC、PRO 和多随机种子统计，提升实验严谨性；四是探索 CLIP 等视觉语言模型的异常语义提示，使模型在少样本甚至零样本场景下具备更强迁移能力。")

    add_heading(doc, "8 参考文献", 1)
    add_refs(doc)

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
