"""Predeclared comparisons. Keep development-only choices independent of val2017."""

from .protocol import RUN

HERE = RUN / "aligned"
STUDY = RUN / "m04/study"
LAYERS = HERE / "layers"
START = "t3_m3_t3_w8"
ZONES = ("backbone", "ss2d", "transformer")
NAMES = {
    "backbone": "影像骨幹",
    "ss2d": "SS2D 掃描",
    "transformer": "Transformer 關節注意力",
    "pair": "前兩區合訓",
}
BITS = {
    "base": ("原始配置", START),
    "backbone": ("只提高影像骨幹", "t4_m3_t3_w8"),
    "ss2d": ("只提高 SS2D", "t3_m4_t3_w8"),
    "transformer": ("只提高 Transformer", "t3_m3_t4_w8"),
    "head7": ("輸出降到 7 位元", "t3_m3_t3_t7"),
    "head4": ("輸出降到 4 位元", "t3_m3_t3_t4"),
    "combined": ("分區碼表加 SS2D 時間校正", "t4_m4_t4_w8"),
}
# These four controls have identical matrix widths and a fixed readout.
CONTROLS = {
    "uniform4": ("等距取整", "w4_w4_w4_w8"),
    "lsq4": ("LSQ 學習尺度", "lsq4_lsq4_lsq4_w8"),
    "table4": ("依各區分布決定碼值", "t4_t4_t4_w8"),
    "time4": ("分布碼表加 SS2D 時間校正", "t4_m4_t4_w8"),
}
RELEASED = {
    "w8": ("整數基準", "8／8／8／8"),
    "w6467": ("平衡版", "6／4／6／7"),
    "previous": ("原 3 位元訓練版", "3／3／3／8"),
    "parent": ("這輪訓練前", "3／3／3／8"),
    "vector": ("對齊關節和影像特徵", "3／3／3／8"),
    "plain": ("加強正確位置與次選的差距", "3／3／3／8"),
    "spatial": ("依距離與信心加權", "3／3／3／8"),
    "rolled": ("刻意錯開加權的對照", "3／3／3／8"),
    "w4447": ("小型版", "4／4／4／7"),
    "w5447": ("骨幹多留一位", "5／4／4／7"),
}

# Exact historical weights whose COCO matches must be reproducible before comparing.
HISTORY = {
    "w8": "w8_w8_w8_w8",
    "w6467": "f6_f4_f6_c7",
    "w5447": "f5_f4_f4_p7",
    "w4447": "t4_t96g4_f4_c7",
    "previous": "qa0vb_qa0vs_qa0vt_w8",
    **{k: v[1] for k, v in CONTROLS.items() if k != "time4"},
    "feature4": "f4_f4_f4_w8",
}
FIRST = ("previous", "parent", "vector", "plain", "spatial", "rolled")
ONE_CHANGE = {name: spec[1] for name, spec in BITS.items() if name != "base"}
TRAINED = tuple(NAMES)
NEW = tuple("bit-" + k for k in ONE_CHANGE) + tuple("fit-" + k for k in TRAINED)
