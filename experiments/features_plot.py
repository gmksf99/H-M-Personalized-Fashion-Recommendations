"""7단계 실험: features_compare.py의 비교 결과를 그림으로 그린다.

프로젝트 폴더에서 python experiments/features_plot.py 로 실행한다. 값은 README의 피처 비교 표를 옮겨 적은 것이다."""
import sys; sys.path.insert(0, ".")

from src.eda.eda import BASE, BLUE, INK, MUTED, plt, save

# 기본 31개 대비 MAP@12 차이와 95% 구간
EXPERIMENT = [
    ("최근 관심사", .00053, .00011, .00098), ("판매 추세", .00053, -.00002, .00105),
    ("취향 유사도", .00031, -.00015, .00075), ("고객 정보", .00026, -.00021, .00077),
    ("설명 글 유사도", -.00008, -.00054, .00036), ("세부 상품 정보", -.00013, -.00070, .00042),
    ("후보 출처", -.00033, -.00081, .00014), ("참고: 난수만 변경", .00018, -.00024, .00063),
]


def main():
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for y, (name, mean, low, high) in enumerate(reversed(EXPERIMENT)):
        color = BLUE if name in ("최근 관심사", "판매 추세") else BASE
        ax.plot([low * 1000, high * 1000], [y, y], color=color, lw=2.5, solid_capstyle="round")
        ax.plot(mean * 1000, y, "o", color=color, ms=9, mec="white")
        ax.annotate(f"{mean * 1000:+.2f}", (mean * 1000, y), xytext=(0, 7), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(EXPERIMENT)), [e[0] for e in reversed(EXPERIMENT)], color=INK)
    ax.set(title="피처 묶음을 하나씩 더했을 때 (파란색 = 선택)", xlabel="기본 31개 대비 MAP@12 변화 (×0.001), 선은 95% 구간", ylim=(-0.5, len(EXPERIMENT) - 0.3))
    ax.grid(axis="x")
    save(fig, "08_feature_experiment.png")


if __name__ == "__main__":
    main()
