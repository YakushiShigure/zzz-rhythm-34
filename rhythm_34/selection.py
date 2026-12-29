"""绝区零选曲页的无状态识别。输入采用一条龙的 1920×1080 RGB 截图。"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ROWS_Y = (300, 423, 546, 668, 791)
ROW_X = 410
SWITCH_XY = (1683, 884)
START_XY = (1720, 1028)
_DISCS_X = (730, 861)


@dataclass(frozen=True, slots=True)
class Menu:
    """ranks 每行依次表示简单、困难是否有蓝白 S+。选中锁定行时无难度。"""

    selected: int
    hard: bool | None
    unlocked: tuple[bool, ...]
    ranks: tuple[tuple[bool, bool], ...]


def _hsv(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)


def _red_fraction(rgb: np.ndarray) -> float:
    h, s, v = cv2.split(_hsv(rgb))
    return float(np.mean(((h <= 10) | (h >= 169)) & (s >= 102) & (v >= 125)))


def _has_button(rgb: np.ndarray) -> bool:
    """只取按钮内侧，避开外框、阴影和两边的图标。"""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.mean(gray < 95) > 0.32 and np.mean(gray >= 171) > 0.008


def _difficulty(rgb: np.ndarray) -> bool | None:
    left = rgb[866:902, 1592:1672]
    right = rgb[866:902, 1697:1777]
    red = _red_fraction(left)
    h, s, v = cv2.split(_hsv(right))
    # 实测简单为右侧橙黄色（H 约 20），困难为左侧红色。
    easy = float(np.mean((h >= 12) & (h <= 32) & (s >= 92) & (v >= 112)))
    vivid = float(np.mean((s >= 85) & (v >= 112)))
    if red > 0.19 and vivid < 0.09:
        return True
    if easy > 0.19 and red < 0.09:
        return False
    # 切换动画中可能同时有两种颜色，也可能都没有。
    return None


def _selected_row(rgb: np.ndarray) -> int | None:
    """要求黄色描边跨越整行，不能把局部歌曲名、评分或光效当成选中。"""
    hsv = _hsv(rgb[240:851, 111:957])
    yellow = cv2.inRange(hsv, (15, 85, 153), (40, 255, 255))
    hits = []
    for i, row in enumerate(ROWS_Y):
        y = row - 240
        top = yellow[y - 56:y - 39, 65:785]
        bottom = yellow[y + 39:y + 57, 65:785]
        left = yellow[y - 30:y + 31, 6:29]
        right = yellow[y - 30:y + 31, 818:845]
        edges = (
            np.mean(top.any(axis=0)) > 0.62,
            np.mean(bottom.any(axis=0)) > 0.62,
            np.mean(left.any(axis=1)) > 0.52,
            np.mean(right.any(axis=1)) > 0.52,
        )
        if sum(edges) >= 3:
            hits.append(i)
    return hits[0] if len(hits) == 1 else None


def _open_title(rgb: np.ndarray) -> bool:
    """要求文字笔画足够亮且有一定横向跨度。灰色锁图标不在本区域内。"""
    white = cv2.inRange(rgb, (171, 171, 171), (255, 255, 255))
    columns = np.flatnonzero((white != 0).sum(axis=0) >= 2)
    return bool(
        cv2.countNonZero(white) >= 70
        and columns.size >= 12
        and columns[-1] - columns[0] >= 24
    )


def _locked(rgb: np.ndarray, y: int) -> bool:
    """用末列灰锁的两侧和黑色锁芯确认未开放，避免把缺失的标题当锁。"""
    gray = cv2.cvtColor(rgb[y-12:y+12, 860:919], cv2.COLOR_RGB2GRAY)
    sides = np.hstack((gray[:, 3:10], gray[:, 49:56]))
    return bool(np.mean((sides > 73) & (sides < 150)) > .68
                and np.mean(gray[8:20, 22:37] < 61) > .62)


def _has_s_plus(rgb: np.ndarray) -> bool:
    """110 像素唱片。检查蓝白主字形和独立的十字，两者必须同时出现。"""
    r, g, b = cv2.split(rgb.astype(np.int16))
    blue = ((b > 152) & (g > 132) & (b-r > 12) & (g-r > 4)).astype(np.uint8)
    if cv2.countNonZero(blue) < 460:
        return False
    # 实测唱片中心附近主字形 53×51，右上角 (+34,-35) 处加号 18×18。
    # 允许亮部接近纯白，避免只剩个别像素时将加号判成断笔。
    mask = blue | ((r >= 201) & (g >= 225) & (b >= 232)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # 选中行边框能容许约 10 像素偏移。两枚字形随唱片一起移动，
    # 先找候选，再用两者的相对位置确认，避免边框可读时漏掉已获的 S+。
    mains = []
    crosses = []
    for idx, (x,y,w,h,area) in enumerate(stats[1:],1):
        cx,cy = x + w/2, y + h/2
        if (abs(cx-54) <= 13 and abs(cy-53) <= 13 and
                32 <= w <= 66 and 39 <= h <= 63 and .22 < area/(w*h) < .82):
            body = labels[y:y+h,x:x+w] == idx
            if np.count_nonzero(blue[y:y+h,x:x+w][body]) >= 400:
                mains.append((cx, cy))
        elif (abs(cx-89) <= 13 and abs(cy-20) <= 13 and
              12 <= w <= 25 and 12 <= h <= 25 and .7 < w/h < 1.42 and
              .27 < area/(w*h) < .74):
            glyph = labels[y:y+h,x:x+w] == idx
            across = glyph[h//3:2*h//3+1].sum(axis=1).max()
            down = glyph[:, w//3:2*w//3+1].sum(axis=0).max()
            if across >= .76*w and down >= .67*h:
                crosses.append((cx, cy))
    return any(abs(px - sx - 35) <= 7 and abs(sy - py - 33) <= 7
               for sx, sy in mains for px, py in crosses)


def read_menu(rgb: np.ndarray) -> Menu | None:
    """稳定选曲画面返回识别结果。尺寸、控件、难度或选中行不明确时返回 None。"""
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.shape != (1080, 1920, 3)
    ):
        return None
    if _red_fraction(rgb[23:80, 68:156]) < 0.085:
        return None
    green = cv2.inRange(_hsv(rgb[772:862, 980:1149]), (34, 67, 115), (94, 255, 255))
    if cv2.countNonZero(green) < green.size * 0.04:
        return None
    if not (_has_button(rgb[1008:1050, 1310:1524]) and _has_button(rgb[1008:1050, 1612:1827])):
        return None
    hard = _difficulty(rgb)
    selected = _selected_row(rgb)
    if selected is None:
        return None
    unlocked = []
    ranks = []
    for y in ROWS_Y:
        title = rgb[y - 35:y + 36, 165:550]
        if np.mean(cv2.cvtColor(title, cv2.COLOR_RGB2GRAY) < 140) < 0.53:
            return None
        opened = _open_title(title)
        # 标题、锁二者应恰有其一。切换时若标题已经亮起但灰锁还在，
        # 整帧等待重读，避免把仍有灰锁的行列入演奏。
        if opened == _locked(rgb, y):
            return None
        unlocked.append(opened)
        grades = tuple(
            opened and _has_s_plus(rgb[y - 55:y + 55, x - 55:x + 55])
            for x in _DISCS_X
        )
        ranks.append((grades[0], grades[1]))
    if not any(unlocked) or (unlocked[selected] and hard is None):
        return None
    return Menu(selected, hard if unlocked[selected] else None, tuple(unlocked), tuple(ranks))
