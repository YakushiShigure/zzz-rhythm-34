"""只看七张碟片上的蓝环。沿顺时针方向测量进度，不用曲谱或音频。"""
from __future__ import annotations

from statistics import median

import numpy as np


CENTERS = (258, 492, 726, 960, 1194, 1428, 1662)
CENTER_Y = 540
N = 72
_ANGLE = (np.arange(N)[:, None] + .5) * (2 * np.pi / N)
_R = np.array([69, 72, 75, 78, 54])
_X = (np.asarray(CENTERS)[:, None, None] +
      np.rint(np.sin(_ANGLE) * _R).astype(np.intp))
_Y = CENTER_Y - np.rint(np.cos(_ANGLE) * _R).astype(np.intp)


def progress(rgb):
    """每隔五度取四个环上点和一个盘内对照点。整盘蓝光不算进度。"""
    r, g, b = np.moveaxis(rgb[_Y, _X].astype(np.int16), -1, 0)
    blue = (b > 159) & (b-r > 80) & (g > 62) & (g-r > 28) & (b+30 >= g)
    arc = (blue[:, :, :4].sum(2) >= 2)
    # 允许压缩噪声造成一个短缺口，排除起点不在正上方的散光。
    score = np.cumsum(np.where(arc, 1, -3), axis=1)
    count = score.argmax(1) + 1
    ok = (arc[:, :3].sum(1) >= 2) & (score.max(1) >= 4)
    ok &= ((arc & ~blue[:, :, 4]).sum(1) >= .42 * count)
    white = (r[:, :, :4] >= 156) & (g[:, :, :4] >= 184) & (b[:, :, :4] >= 205)
    full = (white.sum(2) >= 2).sum(1) >= N*.73
    return np.where(ok, count / N, 0.), full


class Sweep:
    def __init__(self):
        self.stamp = self.last = -100.
        self.first = self.peak = 0.
        self.duration = None
        self.confirmed = False
        self.accepted = False
        self.origin = -100.

    def add(self, now, fraction, hint):
        if now - self.last > .24 or (self.peak > .65 and fraction < .23):
            self.stamp = self.last = now
            self.first = self.peak = fraction
            self.origin = now - min(.14, hint * max(0., fraction - .014))
            self.duration = None
            self.confirmed = False
            self.accepted = False
            return True
        if fraction > self.peak:
            gain = fraction - self.first
            if gain >= .09:
                speed = (now - self.stamp) / gain
                if .10 <= speed <= 3.1:
                    self.duration = speed
                    self.confirmed = True
                    self.origin = self.stamp - min(.25, speed * max(0., self.first - .014))
            self.peak = fraction
        self.last = now
        return False


class Rings:
    def __init__(self):
        self.tracks = [Sweep() for _ in range(7)]
        self.holds = self.finished = self.estimated = 0
        self.preview = self.endpoints = 0
        self.pressed = self.end = None
        self.reason = ''
        self.target = -100.
        self.full = False
        self.last_release = -100.
        self.pending_duration = None
        self.duration = None

    def sample(self, rgb, now):
        frac, white = progress(rgb)
        starts = np.zeros(7, dtype=bool)
        # 不将多个盘同帧受到的全屏特效当成一串新提示。
        if np.count_nonzero(frac) >= 3:
            frac[:] = 0
        for i in np.flatnonzero(frac):
            track = self.tracks[i]
            if frac[i] > .93 and now-track.last > .24:
                continue
            hint = next((p.duration for p in reversed(self.tracks[:i])
                         if p.duration and now-p.last < 2.5), .4)
            starts[i] = track.add(now, float(frac[i]), hint)
        self.preview += int(starts[:6].sum())
        self.endpoints += int(starts[6])
        self.full = bool(white[6]) and white.sum() <= 2
        return starts

    def mask(self, now):
        # 满圈后的白色盘沿只代表长按结束，不能再触发一次点按。
        return np.array([now-s.last <= .26 for s in self.tracks])

    def classify(self, edges):
        cues = [self.tracks[i] for i, t in edges if abs(self.tracks[i].origin-t) < .18]
        durations = [p.duration for p in cues if p.duration is not None]
        self.pending_duration = median(durations) if durations else None
        return bool(durations or len(cues) >= 2)

    def start(self, now, target):
        self.holds += 1
        self.pressed = now
        self.target = now if target is None else max(now-.15, min(now+.17, target))
        self.duration = self.pending_duration
        self.end = self.target + (self.duration if self.duration else .8)
        self.reason = ''

    def release_now(self, now):
        if self.pressed is None:
            return False
        last = self.tracks[6]
        visible = last.stamp >= self.target - .21 and last.last >= self.pressed - .16
        if visible and last.duration is not None:
            # 以末盘自身速度修正，兼容提示中途加速和变速。
            self.end = last.stamp + last.duration * (1.014-last.first)
        if (visible and last.peak >= .972 or
                self.full and now-self.target >= .085 and
                (visible or now >= self.end-.09)):
            self.reason = "满圈"
        elif visible and last.peak >= .65 and now-last.last >= .05:
            self.reason = "环消失"
        elif visible and last.confirmed and now >= self.end-.005 and last.peak >= .74:
            self.reason = "末盘估时"
        elif now >= self.end+.035 and (not visible or now-last.last > .09):
            self.reason = "前盘估时"
        elif now - self.pressed >= 3.2:
            self.reason = "超时"
        else:
            return False
        self.last_release = now
        if self.reason in ("满圈", "环消失", "末盘估时"):
            self.finished += 1
        elif self.reason == "前盘估时":
            self.estimated += 1
        self.pressed = None
        return True
