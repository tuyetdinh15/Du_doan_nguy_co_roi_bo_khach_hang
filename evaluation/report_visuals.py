"""Tao bang va so do de nhin cho ket qua so sanh mo hinh.

Duoc goi tu evaluation/compare_models.py (khong huan luyen, chi ve lai tu so lieu da tinh).
Dau ra trong output/:
- bang_so_sanh.png        : bang ket qua valid + test, to dam gia tri cao nhat moi cot
- bieu_do_so_sanh.png     : cot nhom 5 chi so cua 3 mo hinh (test)
- dashboard_tong_hop.png  : 1 trang gom bieu do cot, ROC va 3 ma tran nham lan
- nhan_xet_danh_gia.md    : nhan xet bang loi, tu viet tu so lieu that moi lan chay
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from classification_metrics import (
    DECIMALS,
    DISPLAY_NAMES,
    METRIC_NAMES,
    MODEL_NAMES,
    OUTPUT_DIR,
    THRESHOLD,
    compute_confusion,
    selection_key,
)
from plot_results import MODEL_COLORS, draw_confusion, draw_roc

DPI = 150
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "roc_auc": "ROC-AUC",
}
HEADER_COLOR = "#1f3b63"
BEST_COLOR = "#cfe8cf"
CHOSEN_COLOR = "#fff2cc"


def _best_per_metric(metrics_by_model):
    """Mo hinh co gia tri cao nhat o moi chi so (so sanh tren gia tri da lam tron)."""
    best = {}
    for m in METRIC_NAMES:
        values = {n: round(metrics_by_model[n][m], DECIMALS) for n in MODEL_NAMES}
        top = max(values.values())
        best[m] = {n for n, v in values.items() if v == top}
    return best


# ---------------------------------------------------------------- terminal
def print_pretty_table(valid_metrics, test_metrics, best_name):
    """In bang co khung, danh dau * o gia tri cao nhat moi cot."""
    name_w = max(len(DISPLAY_NAMES[n]) for n in MODEL_NAMES) + 2
    col_w = 11
    headers = [METRIC_LABELS[m] for m in METRIC_NAMES]

    def line(left, mid, right):
        return left + "─" * name_w + (mid + "─" * col_w) * len(headers) + right

    for title, metrics in (("TẬP VALID (dùng để chọn mô hình)", valid_metrics),
                           ("TẬP TEST (đánh giá cuối cùng)", test_metrics)):
        best = _best_per_metric(metrics)
        print(f"\n{title}")
        print(line("┌", "┬", "┐"))
        print("│" + "Mô hình".center(name_w) + "".join("│" + h.center(col_w) for h in headers) + "│")
        print(line("├", "┼", "┤"))
        for n in MODEL_NAMES:
            label = DISPLAY_NAMES[n] + (" ◄" if n == best_name else "")
            cells = ""
            for m in METRIC_NAMES:
                mark = "*" if n in best[m] else " "
                cells += "│" + f"{metrics[n][m]:.{DECIMALS}f}{mark}".center(col_w)
            print("│" + (" " + label).ljust(name_w) + cells + "│")
        print(line("└", "┴", "┘"))
    print("\n* = cao nhất ở cột đó    ◄ = mô hình được chọn trên tập valid")


# ---------------------------------------------------------------- hinh anh
def _draw_table(ax, metrics_by_model, title, best_name):
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=0)
    best = _best_per_metric(metrics_by_model)

    cell_text = []
    for n in MODEL_NAMES:
        label = DISPLAY_NAMES[n] + ("  (được chọn)" if n == best_name else "")
        cell_text.append([label] + [f"{metrics_by_model[n][m]:.{DECIMALS}f}" for m in METRIC_NAMES])

    table = ax.table(
        cellText=cell_text,
        colLabels=["Mô hình"] + [METRIC_LABELS[m] for m in METRIC_NAMES],
        cellLoc="center",
        loc="upper center",
        bbox=[0, 0, 1, 0.88],
        colWidths=[0.30] + [0.14] * len(METRIC_NAMES),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#bbbbbb")
        if row == 0:
            cell.set_facecolor(HEADER_COLOR)
            cell.set_text_props(color="white", fontweight="bold")
            continue
        name = MODEL_NAMES[row - 1]
        if col == 0:
            cell.set_text_props(ha="left", fontweight="bold")
            cell._loc = "left"
            cell.set_facecolor(CHOSEN_COLOR if name == best_name else "#f4f4f4")
        else:
            metric = METRIC_NAMES[col - 1]
            if name in best[metric]:
                cell.set_facecolor(BEST_COLOR)
                cell.set_text_props(fontweight="bold")
            else:
                cell.set_facecolor("white")


def plot_comparison_table(valid_metrics, test_metrics, best_name, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6))
    _draw_table(axes[0], valid_metrics, "Kết quả trên tập VALID (dùng để chọn mô hình)", best_name)
    _draw_table(axes[1], test_metrics, "Kết quả trên tập TEST (đánh giá cuối cùng)", best_name)
    fig.text(
        0.5, 0.015,
        "Ô xanh = giá trị cao nhất ở cột đó  |  Ô vàng = mô hình được chọn trên tập valid  |  "
        f"Ngưỡng phân loại {THRESHOLD}",
        ha="center", fontsize=9, color="#444444",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)


def draw_metric_bars(ax, metrics_by_model, title):
    x = np.arange(len(METRIC_NAMES))
    width = 0.26
    for i, n in enumerate(MODEL_NAMES):
        vals = [metrics_by_model[n][m] for m in METRIC_NAMES]
        bars = ax.bar(
            x + (i - 1) * width, vals, width,
            label=DISPLAY_NAMES[n], color=MODEL_COLORS[n],
        )
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8, rotation=90)
    ax.set_xticks(x, labels=[METRIC_LABELS[m] for m in METRIC_NAMES])
    ax.set_ylim(0, 1.15)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", ncol=3, fontsize=9, frameon=False)


def plot_metric_bars(test_metrics, save_path):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    draw_metric_bars(ax, test_metrics, "So sánh 3 mô hình trên tập test")
    fig.tight_layout()
    fig.savefig(save_path, dpi=DPI)
    plt.close(fig)


def plot_dashboard(y_test, probs_test, test_metrics, best_name, save_path):
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 1], hspace=0.38, wspace=1.4)

    ax_bar = fig.add_subplot(gs[0, :3])
    draw_metric_bars(ax_bar, test_metrics, "So sánh các chỉ số (tập test)")

    ax_roc = fig.add_subplot(gs[0, 3:])
    draw_roc(ax_roc, y_test, probs_test)
    ax_roc.set_title("Đường cong ROC - lớp Rời bỏ (tập test)", fontsize=12, fontweight="bold")

    for i, n in enumerate(MODEL_NAMES):
        ax = fig.add_subplot(gs[1, i * 2:(i + 1) * 2])
        draw_confusion(ax, compute_confusion(y_test, probs_test[n]), DISPLAY_NAMES[n])

    fig.suptitle(
        "DỰ ĐOÁN NGUY CƠ RỜI BỎ KHÁCH HÀNG - TỔNG HỢP ĐÁNH GIÁ MÔ HÌNH",
        fontsize=16, fontweight="bold", y=0.985,
    )
    fig.text(
        0.5, 0.012,
        f"Mô hình được chọn trên tập valid: {DISPLAY_NAMES[best_name]}  |  Ngưỡng {THRESHOLD}  |  "
        "% trong ma trận nhầm lẫn tính theo từng hàng (nhãn thực tế)",
        ha="center", fontsize=10, color="#444444",
    )
    fig.savefig(save_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- nhan xet bang loi
def _top(metrics_by_model, metric):
    """Ten mo hinh co chi so cao nhat (so sanh tren gia tri lam tron)."""
    return max(MODEL_NAMES, key=lambda n: round(metrics_by_model[n][metric], DECIMALS))


def _auc_level(auc):
    if auc >= 0.9:
        return "rất tốt"
    if auc >= 0.8:
        return "khá tốt"
    if auc >= 0.7:
        return "ở mức trung bình khá"
    return "còn hạn chế"


def build_written_evaluation(valid_metrics, test_metrics, y_test, probs_test, best_name):
    """Nhan xet bang loi. Moi con so deu lay tu ket qua vua chay, khong nhap tay.

    Tra ve danh sach (tieu de, [doan van]); doan bat dau bang "- " la gach dau dong.
    """
    D = DISPLAY_NAMES
    y_arr = np.asarray(y_test)
    n_total, n_pos = len(y_arr), int((y_arr == 1).sum())
    det = {}
    for n in MODEL_NAMES:
        tn, fp, fn, tp = compute_confusion(y_test, probs_test[n]).ravel()
        det[n] = {"fp": int(fp), "fn": int(fn), "tp": int(tp)}

    def f(x):
        return f"{x:.{DECIMALS}f}"

    vb, tb = valid_metrics[best_name], test_metrics[best_name]
    best_test = max(MODEL_NAMES, key=lambda n: selection_key(test_metrics[n]))

    # --- 1. Mo hinh duoc chon
    s1 = [
        f"Ba mô hình được so sánh trên tập valid theo F1 của lớp Rời bỏ (nếu bằng nhau thì xét Recall, "
        f"rồi ROC-AUC). Mô hình được chọn là {D[best_name]} với F1 = {f(vb['f1'])}, "
        f"Recall = {f(vb['recall'])}, ROC-AUC = {f(vb['roc_auc'])} trên tập valid.",
        f"Trên tập test (đánh giá cuối cùng), {D[best_name]} đạt Accuracy = {f(tb['accuracy'])}, "
        f"Precision = {f(tb['precision'])}, Recall = {f(tb['recall'])}, F1 = {f(tb['f1'])}, "
        f"ROC-AUC = {f(tb['roc_auc'])}.",
    ]
    if best_test == best_name:
        s1.append(f"{D[best_name]} cũng có F1 cao nhất trên tập test, nên lựa chọn trên tập valid được xác nhận.")
    else:
        s1.append(
            f"Trên tập test, {D[best_test]} có F1 cao hơn ({f(test_metrics[best_test]['f1'])}), nhưng theo quy ước "
            f"tập test không dùng để đổi mô hình nên mô hình đã chọn trên valid được giữ nguyên."
        )

    # --- 2. Tung mo hinh
    s2 = [
        "Precision cho biết trong số khách hàng bị cảnh báo sẽ rời bỏ thì bao nhiêu phần trăm thực sự rời bỏ. "
        "Recall cho biết trong số khách hàng thực sự rời bỏ thì bao nhiêu phần trăm được phát hiện.",
        f"Tập test có {n_total:,} khách hàng, trong đó {n_pos:,} khách hàng thực sự rời bỏ.",
    ]
    for n in MODEL_NAMES:
        d, m = det[n], test_metrics[n]
        wrong = d["fp"] + d["fn"]
        s2.append(
            f"- {D[n]}: phát hiện đúng {d['tp']:,}/{n_pos:,} khách hàng rời bỏ (Recall {m['recall'] * 100:.2f}%), "
            f"bỏ sót {d['fn']:,}. Cảnh báo nhầm {d['fp']:,} khách hàng không rời bỏ (Precision {m['precision'] * 100:.2f}%). "
            f"Tổng dự đoán sai {wrong:,}/{n_total:,} ({wrong / n_total * 100:.2f}%)."
        )

    # --- 3. So sanh
    by_f1 = sorted(MODEL_NAMES, key=lambda n: round(test_metrics[n]["f1"], DECIMALS), reverse=True)
    by_auc = sorted(MODEL_NAMES, key=lambda n: round(test_metrics[n]["roc_auc"], DECIMALS), reverse=True)
    rank = lambda order, k: " > ".join(f"{D[n]} ({f(test_metrics[n][k])})" for n in order)
    s3 = [
        f"- Xếp hạng theo F1 (test): {rank(by_f1, 'f1')}.",
        f"- Xếp hạng theo ROC-AUC (test): {rank(by_auc, 'roc_auc')}.",
    ]
    top1, top2, last = by_f1[0], by_f1[1], by_f1[-1]
    gap12 = test_metrics[top1]["f1"] - test_metrics[top2]["f1"]
    if gap12 < 0.005:
        s3.append(
            f"{D[top1]} và {D[top2]} gần như ngang nhau (F1 chênh {gap12:.{DECIMALS}f}), "
            f"sự khác biệt giữa hai mô hình này không đáng kể."
        )
    else:
        s3.append(f"{D[top1]} có F1 cao hơn {D[top2]} {gap12:.{DECIMALS}f}.")
    s3.append(
        f"{D[last]} có F1 thấp nhất ({f(test_metrics[last]['f1'])}), kém mô hình cao nhất "
        f"{test_metrics[top1]['f1'] - test_metrics[last]['f1']:.{DECIMALS}f}."
    )
    rec_top, prec_top = _top(test_metrics, "recall"), _top(test_metrics, "precision")
    if rec_top != prec_top:
        s3.append(
            f"Có sự đánh đổi giữa Recall và Precision: {D[rec_top]} phát hiện được nhiều khách hàng rời bỏ nhất "
            f"(Recall {f(test_metrics[rec_top]['recall'])}) nhưng Precision chỉ {f(test_metrics[rec_top]['precision'])}, "
            f"tức cảnh báo nhầm nhiều ({det[rec_top]['fp']:,} khách hàng). Ngược lại {D[prec_top]} cảnh báo chính xác hơn "
            f"(Precision {f(test_metrics[prec_top]['precision'])}) nhưng bỏ sót nhiều hơn "
            f"(Recall {f(test_metrics[prec_top]['recall'])})."
        )

    # --- 4. Lech valid - test
    gaps = {n: test_metrics[n]["f1"] - valid_metrics[n]["f1"] for n in MODEL_NAMES}
    s4 = [
        f"- {D[n]}: F1 valid = {f(valid_metrics[n]['f1'])}, F1 test = {f(test_metrics[n]['f1'])} (lệch {gaps[n]:+.{DECIMALS}f})."
        for n in MODEL_NAMES
    ]
    max_gap = max(abs(g) for g in gaps.values())
    if max_gap < 0.03:
        s4.append(
            f"F1 giữa tập valid và tập test chênh lệch nhỏ (tối đa {max_gap:.{DECIMALS}f}), "
            f"chưa thấy dấu hiệu quá khớp nghiêm trọng."
        )
    else:
        s4.append(
            f"F1 giữa tập valid và tập test chênh tối đa {max_gap:.{DECIMALS}f}, "
            f"cần thận trọng vì có thể mô hình bị quá khớp."
        )

    # --- 5. Ket luan
    miss_pct = det[best_name]["fn"] / n_pos * 100
    s5 = [
        f"{D[best_name]} có ROC-AUC = {f(tb['roc_auc'])} trên tập test, khả năng phân biệt khách hàng rời bỏ "
        f"và không rời bỏ {_auc_level(tb['roc_auc'])}.",
        f"Hạn chế: với F1 khoảng {tb['f1']:.2f}, mô hình vẫn bỏ sót {miss_pct:.1f}% khách hàng rời bỏ và cảnh báo nhầm "
        f"{det[best_name]['fp']:,} khách hàng không rời bỏ, nên chỉ nên dùng như công cụ hỗ trợ quyết định.",
        "Hướng cải thiện: nếu mục tiêu là hạn chế bỏ sót khách hàng rời bỏ, có thể cân nhắc hạ ngưỡng phân loại "
        "(chọn ngưỡng trên tập valid, không chỉnh trên tập test) hoặc dùng mô hình có Recall cao hơn, "
        "chấp nhận cảnh báo nhầm nhiều hơn.",
    ]

    return [
        ("1. Mô hình được chọn", s1),
        ("2. Đánh giá từng mô hình trên tập test", s2),
        ("3. So sánh giữa các mô hình", s3),
        ("4. Độ lệch giữa tập valid và tập test", s4),
        ("5. Kết luận và hạn chế", s5),
    ]


def write_written_evaluation(sections, save_path):
    lines = [
        "# Nhận xét đánh giá mô hình - Dự đoán nguy cơ rời bỏ khách hàng",
        "",
        "*File này được tạo tự động từ kết quả của lần chạy `evaluation/compare_models.py`; mọi số liệu lấy trực tiếp từ kết quả, không nhập tay.*",
        "",
    ]
    for title, paragraphs in sections:
        lines += [f"## {title}", ""]
        for i, para in enumerate(paragraphs):
            lines.append(para)
            nxt = paragraphs[i + 1] if i + 1 < len(paragraphs) else ""
            if not (para.startswith("- ") and nxt.startswith("- ")):
                lines.append("")
    save_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


# ---------------------------------------------------------------- tong hop
def save_visual_report(valid_metrics, test_metrics, y_test, probs_test, best_name, output_dir=OUTPUT_DIR):
    """Ve bang + bieu do + dashboard va viet nhan xet bang loi (chay sau save_all_plots)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_comparison_table(valid_metrics, test_metrics, best_name, output_dir / "bang_so_sanh.png")
    plot_metric_bars(test_metrics, output_dir / "bieu_do_so_sanh.png")
    plot_dashboard(y_test, probs_test, test_metrics, best_name, output_dir / "dashboard_tong_hop.png")
    sections = build_written_evaluation(valid_metrics, test_metrics, y_test, probs_test, best_name)
    write_written_evaluation(sections, output_dir / "nhan_xet_danh_gia.md")
