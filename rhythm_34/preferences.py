"""扫描模式和单局选择按账号及应用组保存，启动时读取一次。"""
from .plan import TOTAL, Chart

SCAN = "scan"
SELECT = "select"
KEY = "playback"


def read_choice(config) -> tuple[str, int | None]:
    raw = {} if config is None else config.get(KEY, {})
    if not isinstance(raw, dict) or raw.get("mode", SCAN) not in (SCAN, SELECT):
        raise ValueError("音浪模式设置无效，请点击齿轮重新选择模式")
    mode = raw.get("mode", SCAN)
    index = raw.get("chart")
    if type(index) is not int or not 0 <= index < TOTAL:
        index = None
    return mode, index


def save_choice(config, mode: str, index: int | None) -> None:
    if mode not in (SCAN, SELECT) or (index is not None and
            (type(index) is not int or not 0 <= index < TOTAL)):
        raise ValueError("所选模式或关卡无效")
    config.update(KEY, {"mode": mode, "chart": index})


def selected_for_run(config) -> Chart | None:
    mode, index = read_choice(config)
    if mode == SCAN:
        return None
    if index is None:
        raise ValueError("选择模式尚未指定关卡，请点击应用旁的齿轮选择曲目和难度")
    return index // 2, bool(index % 2)
