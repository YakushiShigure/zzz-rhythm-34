"""画面识别。只对一条龙标准 RGB 画面做局部计算。"""
from __future__ import annotations

import cv2
import numpy as np
import re
from copy import copy
from statistics import median
from collections import Counter

from .timing import Clock, HoldClock
from .rings import Rings, CENTERS, CENTER_Y, progress


def result_exit(rgb):
    """确认两条结算统计、重试和退出四个区域，才允许使用下方的退出按钮。"""
    if rgb is None or rgb.shape != (1080,1920,3):
        return None
    def count(x,y,w,h,lo,hi):
        part=rgb[y:y+h,x:x+w]
        return cv2.countNonZero(cv2.inRange(part,lo,hi))
    for y in (529,587):
        if count(760,y-15,400,30,(0,0,0),(57,57,57))<9000:
            return None
        if count(1165,y-16,70,32,(168,168,168),(255,255,255))<30:
            return None
    if count(687,510,68,40,(155,87,0),(255,238,115))<80:
        return None
    if count(687,566,68,40,(123,0,0),(255,110,102))<70:
        return None
    if count(698,659,44,44,(166,48,0),(255,190,95))<115:
        return None
    if count(987,659,44,44,(0,114,0),(117,255,126))<115:
        return None
    for x,w in ((763,142),(1070,100)):
        if count(x,661,w,40,(160,160,160),(255,255,255))<100:
            return None
    return (1120,681)


def result_counts(rgb, ocr, *, retry=False):
    """只在已确认的统计页读取两行数字。空白和低置信度结果均不作零值处理。"""
    if not result_exit(rgb) or ocr is None or not ocr.is_file_existed():
        return None
    values = []
    for y in (529, 587):
        patch = rgb[y-17:y+17,1165:1235].copy()
        text = ocr.run_ocr_single_line(patch, threshold=.80)
        if retry and (not text or not re.fullmatch(r"[0-9]{1,3}", text.strip())):
            # 数字太细或有描边时，用明暗相反的两版局部图复核。
            big = cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            candidates = [ocr.run_ocr_single_line(img, threshold=.80) for img in (big, 255-big)]
            votes=Counter(t.strip() for t in candidates if t and re.fullmatch(r"[0-9]{1,3}",t.strip()))
            if len(votes)>1:
                # 正反两种图都读出数字却互相冲突，改用新截图。
                return None
            if not votes or max(votes.values())<2:
                # 将数字紧裁后留等宽边距。对过窄的单个数字进行三种对比度复读。
                gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
                rect=cv2.boundingRect(cv2.inRange(gray,155,255))
                x0,y0,w,h=rect
                if 3<=w<=58 and 9<=h<=33:
                    for limit in (118,168,215):
                        mask=cv2.threshold(gray[y0:y0+h,x0:x0+w],limit,255,cv2.THRESH_BINARY_INV)[1]
                        pad=cv2.copyMakeBorder(mask,5,5,9,9,cv2.BORDER_CONSTANT,value=255)
                        sample=cv2.resize(pad,None,fx=3,fy=3,interpolation=cv2.INTER_CUBIC)
                        guess=ocr.run_ocr_single_line(cv2.cvtColor(sample,cv2.COLOR_GRAY2RGB),threshold=.8)
                        if guess and re.fullmatch(r"[0-9]{1,3}",guess.strip()):
                            votes[guess.strip()]+=1
            best=votes.most_common(2)
            text=(best[0][0] if best and best[0][1]>=2 and
                  (len(best)==1 or best[0][1]>best[1][1]) else None)
        if not text or not re.fullmatch(r"[0-9]{1,3}", text.strip()):
            return None
        values.append(int(text.strip()))
    if sum(values) < 1:
        return None
    return tuple(values)


def drum(rgb):
    """右下圆形红色鼓面。按颜色、尺寸和位置共同筛选。"""
    x0,y0 = 1560,780
    patch = rgb[y0:1058,x0:1910]
    hsv = cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv,(0,135,148),(20,255,255))
    red |= cv2.inRange(hsv,(170,135,148),(179,255,255))
    red = cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,_ = cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours,key=cv2.contourArea,reverse=True):
        x,y,w,h=cv2.boundingRect(contour)
        if 77<w<212 and 44<h<190 and .85<w/h<2.35 and cv2.contourArea(contour)>.46*w*h:
            return x0+x+w//2,y0+y+h//2
    return None


def _screen(rgb):
    """在判鼓面之前检查独立的三个区域。"""
    if rgb is None or rgb.shape!=(1080,1920,3):
        return '尺寸'
    pause=rgb[20:91,43:173:2]
    timer=rgb[19:99,1608:1865:2]
    for name,region in (('暂停',pause),('计时',timer)):
        gray=cv2.cvtColor(region,cv2.COLOR_RGB2GRAY)
        if np.mean(gray<92)<.35 or (gray>162).sum()<22:
            return name
    rail=rgb[520:560:3,260:1660:6]
    if (rail.max(2)<112).mean()<.39:
        return '轨道'
    return ''


def hud(rgb):
    return None if _screen(rgb) else drum(rgb)


def glowing_drum(rgb, previous):
    """仅在已确认的鼓位内复核受光、下沉的鼓面，不根据上一帧直接操作。"""
    if previous is None:
        return None
    x,y=previous
    if not (1660<=x<=1810 and 865<=y<=978):
        return None
    # 鼓面受光会从红色变为橙黄。中心区域不能只有一圈高光，外侧要能看到底座。
    hsv=cv2.cvtColor(rgb[850:1036,1628:1852],cv2.COLOR_RGB2HSV)
    warm=cv2.inRange(hsv,(0,82,153),(36,255,255))
    warm |= cv2.inRange(hsv,(171,100,147),(179,255,255))
    if cv2.countNonZero(warm[53:108,70:155])<1900:
        return None
    if cv2.countNonZero(warm)<4000 or cv2.countNonZero(warm)>25400:
        return None
    if np.count_nonzero(hsv[132:163,35:185,2]<116)<550:
        return None
    centers=rgb[532:549:4,np.asarray(CENTERS[:6])].mean(0)
    if np.count_nonzero((np.ptp(centers,axis=1)>28)&(centers.max(1)>118))<2:
        return None
    return previous


# 16×16 像素分块。每个位置只比较盘沿和盘心，避免背景灯光、观众动作引发误击。
_X=np.arange(120)*16+8
_Y=np.arange(14)*16+436
_RAD=np.hypot(_X[None,None,:]-np.asarray(CENTERS)[:,None,None],
              _Y[None,:,None]-CENTER_Y)
_RIM=tuple(np.where((r>=88)&(r<108)) for r in _RAD)
_INSIDE=tuple(np.where(r<27) for r in _RAD)


def lane_features(lane):
    edges=np.asarray([lane[sel].mean(0) for sel in _RIM])
    color=np.asarray([lane[sel].mean(0) for sel in _INSIDE])
    return edges,color


_BX=np.asarray(CENTERS)[:,None,None]+np.array([-47,-24,0,24,47])
_BY=np.array([399,417,433,647,663,681])[:,None]


def gold_beams(rgb):
    """盘沿被遮时，在唱片正上和正下同时确认金色竖条，屏幕泛光不算。"""
    r,g,b=np.moveaxis(rgb[_BY,_BX].astype(np.int16),-1,0)
    gold=(r>222)&(g>187)&(r-b>38)&(g-b>16)&(r+10>=g)
    seen=(gold[:,:3].sum((1,2))>=10)&(gold[:,3:].sum((1,2))>=10)
    seen[6]=False
    if seen.sum()>2:
        seen[:]=False
    return seen


class Reader:
    def __init__(self,lead_ms=65,*,recover_pairs=False,detect_holds=False):
        self.clock=Clock(lead_ms,recover_pairs=recover_pairs)
        self.clock.variable_layout=detect_holds and not recover_pairs
        self.clock.repair_tail=self.clock.variable_layout
        self.clock.mixed=detect_holds
        self.rings=Rings() if detect_holds else None
        self.hold_clock=HoldClock(lead_ms) if detect_holds else None
        self.beat_clock=self.clock
        self.overlaps=0
        self.conflicts=0
        self.sources=""
        self.last_kind=None
        self.drop_hud=0
        self.rejects={'暂停':0,'计时':0,'轨道':0,'鼓面':0,'尺寸':0}
        self.strict_at=-100.
        self.strict_frames=0
        self.glow_frames=0
        self.after_hit_loss=0
        self.extra_beams=0
        self.beam=False
        self.max_capture=0.
        self.stalls=[0,0,0]
        self.queued=None
        self.pressed_at=None
        self.want_hold=False
        self.last_beat=-100.
        self.fixed_pairs = recover_pairs
        self.pair_streak = 0
        self.mode_changes = 0
        self.simultaneous = 0
        self.incomplete = 0
        self.incomplete_shapes = Counter()
        self.pair_taps = 0
        self.slot_counts = [0] * 6
        self.sent=0
        self.ignored_flashes=0
        self.late=0
        self.max_gap=0
        self.high=np.zeros(7,dtype=bool)
        self.last=-20
        self.start=None
        self.taps=0
        self.last_point=None
        self.previous=None
        self.horizon=0.0
        self.shadow=[]
        self.shadow_high=None
        self.shadow_seen=self.shadow_used=self.shadow_resets=0
        self.shadow_stats=Counter()
        self.issues=[]
        self.last_issue=None

    def start_press(self, now):
        self.pressed_at=now
        self.rings.start(now, self.beat_clock.last_target)

    def cancel_press(self):
        self.pressed_at=None
        if self.rings is not None:
            self.rings.pressed=None

    def release_now(self, now):
        return (self.pressed_at is not None and
                (now-self.last > .19 or self.rings.release_now(now)))

    def _set_pairs(self, enabled):
        if self.clock.recover_pairs != enabled:
            self.clock.recover_pairs = enabled
            self.mode_changes += 1

    def _filter(self, rising, now):
        # 上一组反馈可能和新组首盘同帧，也可能晚几帧才亮。
        # last_target 是预测的末拍，剔除了本局的提前量和调度等待。
        clock = self.clock
        target = clock.last_target
        after_hit = target is not None and -.035 <= now - target <= .35
        # 只在第五首困难的短间隔前盘之后处理。若 5、6 同属上一击的
        # 反馈窗口，不能仅删掉 6 后便把同帧的 5 当成独立的实测亮点。
        if (clock.fast_tail and after_hit and rising[4] and rising[5]
                and self._close_pair_pending(now)):
            if rising.sum() > 2:
                rising[:] = False
            else:
                rising[4] = False
            self.shadow_stats["过早同亮"] += 1
        if after_hit and (rising[5] or rising[6]):
            # 如果新组已经有连续的前序提示，第六盘仍可能是真实提示。
            if clock.fired or len(clock.edges) < 3 or clock.edges[-1][0] < 3:
                self.ignored_flashes += int(rising[5])
                rising[5:7] = False
        if rising.sum() >= 3:
            rising[:] = False
            return
        if not self.fixed_pairs and (rising[1] or rising[3] or rising[5]):
            # 六盘提示可以在同一首曲子中途出现。恢复全盘后再处理当前帧。
            self.pair_streak = 0
            self._set_pairs(False)
        if clock.recover_pairs:
            self.ignored_flashes += int(rising[5])
            rising[[1,3,5,6]] = False

    def _learn_group(self):
        # 连续两组都完整观察到 1、3、5 号盘，才启用缺拍恢复。
        # 只使用当前一局的视觉特征，切歌或切难度后重新判断。
        c = self.clock
        if c.recover_pairs:
            self.pair_taps += 1
        if not self.fixed_pairs and c.reason == "预测":
            slots = tuple(i for i, _ in c.edges)
            if slots == (0, 2, 4):
                self.pair_streak += 1
                if self.pair_streak >= 2:
                    self._set_pairs(True)
            elif not c.recover_pairs:
                self.pair_streak = 0

    def _separate_groups(self, onsets, now):
        """新首盘和上一组的五、六盘同帧时，先用已看到的前盘检验尾盘。"""
        c=self.clock
        first,tail=onsets
        if first>1 or tail<4 or not c.variable_layout:
            return onsets
        if c.fired or not c.edges:
            return [first]
        if len(c.edges)<2:
            return onsets
        i,a=c.edges[0]
        j,b=c.edges[-1]
        if j<tail and j>i and now-b>.038:
            dt=(b-a)/(j-i)
            if .075<=dt<=.70 and abs(now-b-(tail-j)*dt)<.068:
                # 只接收当前组内速度吻合的末端提示。实际击打仍由 update 决定。
                c.edges.append((tail,now))
                old_due=c.due
                c.due=c._estimate()
                if c.due is None:
                    c.edges.pop()
                    c.due=old_due
                else:
                    self.slot_counts[tail]+=1
        if c.due is not None and -.145<=c.due-now<=.60:
            c.split_starts+=1
            return [first]
        return onsets

    def _close_pair_pending(self, now):
        c = self.clock
        if (not c.fast_tail or not c.variable_layout or c.recover_pairs
                or c.fired or c.due is not None or c.last_target is None or self.queued is not None
                or len(c.edges) != 2 or c.edges[0][0] != 0 or c.edges[1][0] != 1
                or len(c.history) < 3):
            return False
        first, second = c.edges[0][1], c.edges[1][1]
        return (0 < second-first < .075 and -.09 <= first-c.last_target <= .20
                and self.pressed_at is None and not self.want_hold and not self.rings.full
                and now-self.rings.last_release >= .65 and not self.rings.mask(now).any()
                and (self.hold_clock.fired or self.hold_clock.due is None))

    def _recover_close_pair(self, onsets, flash, now):
        """第五首困难。只复核原流程会丢弃的同帧后盘或孤立末盘。"""
        c = self.clock
        if not self._close_pair_pending(now):
            return onsets
        second = c.edges[1][1]
        if now-second <= .15 or now-self.last_beat <= .35:
            return onsets
        if flash and (not onsets or (len(onsets) == 1 and onsets[0] <= 1)):
            slot = 6
        elif len(onsets) == 2 and onsets[-1] in (4, 5) and not flash:
            slot = onsets[-1]
        else:
            return onsets
        # 1、2 盘挤在一起时不使用二者的间隔外推。用上一击和当前后盘
        # 估计跨度，并要求局内至少三次独立观测支持这个速度。
        elapsed = now-c.last_target
        step = elapsed/slot
        speeds = []
        for old in c.history[-16:]:
            if old <= 0:
                continue
            speed = min((old*.5, old, old*2), key=lambda v: abs(v-step))
            if .075 <= speed <= .175 and abs(speed-step) <= min(.012, .115*speed):
                speeds.append(speed)
        if len(speeds) < 3:
            return onsets
        speed = median(speeds)
        if (median(abs(s-speed) for s in speeds) > .009
                or abs(elapsed-slot*speed) > .055
                or abs(now-second-(slot-1)*speed) > .095):
            return onsets
        # 保留同帧到达的下一组首盘。沿用原时钟的提前量、互斥和去重。
        c.edges.append((slot, now))
        c.observed = speed
        c.due = now + (6-slot)*speed - c.lead
        c.adjusted = True
        c.from_tail = c.from_late_start = False
        c.fit_kind = "近邻前盘复核"
        if slot < 6:
            self.slot_counts[slot] += 1
        self._issue("末盘亮起复核" if slot == 6 else "后盘同亮复核", c)
        return [i for i in onsets if i <= 1]

    def _issue(self,reason,c):
        if not (self.clock.fast_tail or self.clock.even_tail) or not c.edges or c.fired:
            return
        ident=(reason,c.edges[0])
        if ident==self.last_issue or len(self.issues)>=12:
            return
        self.last_issue=ident
        shape=''.join(str(k+1) for k,t in c.edges)
        spans='/'.join(str(round(1000*(v-u))) for (_,u),(_,v) in zip(c.edges,c.edges[1:]))
        self.issues.append(f"按键{self.sent}后{reason} {shape} 间隔{spans or '-'}ms 有预测{int(c.due is not None)}")

    def _preview(self,rgb,now,reason):
        # 鼓面短暂被击打动画遮住时，只记早段上升沿。此处不更新时间、不执行预测。
        if not (self.clock.even_tail or self.clock.fast_tail):
            return
        if (reason!='鼓面' or self.strict_frames<2 or self.last_point is None
                or not 0<now-self.last<=.44 or not 0<now-self.last_beat<=.64
                or now-self.strict_at>.74 or self.pressed_at is not None
                or now-self.rings.last_release<.32):
            self.shadow.clear()
            self.shadow_high=None
            return
        edge,core=lane_features(cv2.resize(rgb[428:652],(120,14),interpolation=cv2.INTER_AREA))
        color=(core.max(1)>112)&(np.ptp(core,axis=1)>23)
        if color[:6].sum()<2:
            self.shadow.clear()
            self.shadow_high=None
            return
        bright=color&(edge[:,0]>138)&(edge[:,1]>119)
        if self.beam:
            bright |= color & gold_beams(rgb)
        old=self.high if self.shadow_high is None else self.shadow_high
        up=bright & ~old
        self.shadow_high=bright|(old&(edge[:,0]>112)&(edge[:,1]>98))
        # 蓝环、满圈和击打反馈均不能当作下一组的早段提示。
        if up[:4].sum()!=1 or up[:6].sum()>1:
            return
        i=int(np.flatnonzero(up)[0])
        fraction,white=progress(rgb)
        if fraction[i]>0 or white[i] or self.rings.mask(now)[i]:
            return
        if self.shadow and (i<=self.shadow[-1][0] or now-self.shadow[-1][1]<.055):
            return
        if not self.shadow and i>1:
            return
        self.shadow_seen+=1
        self.shadow.append((i,now))

    def _restore_fast(self,onsets,stamp,now):
        """不要因恢复时仍亮着的首盘或第二盘，提前清空遮挡期间的观测。"""
        c=self.clock
        if (now-self.shadow[0][1]>.92 or self.pressed_at is not None
                or self.rings.last_release>=self.shadow[0][1]):
            self.shadow.clear()
            self.shadow_stats["过期或长按"]+=1
            return
        if not onsets:
            return
        if len(onsets)!=1:
            self.shadow.clear()
            self.shadow_stats["同时亮起"]+=1
            return
        i=onsets[0]
        if i<2:
            # 让本帧照常交给时钟，不把同槽仍亮当作第二个独立证据。
            # 若同槽已经熄灭又重新出现，或顺序反转，放弃旧组。
            first=self.shadow[0]
            same=next((t for k,t in self.shadow if k==i),None)
            if i<first[0] or (same is not None and stamp-same>.34):
                self.shadow.clear()
                self.shadow_stats["起点变化"]+=1
            else:
                self.shadow_stats["等待后盘"]+=1
            return
        saved,self.shadow=self.shadow,[]
        current=[] if c.fired else c.edges
        if (not c.fired and c.due is not None) or any(k>=2 for k,_ in current):
            self.shadow_stats["保留原组"]+=1
            return
        if any(k>i for k,_ in saved):
            self.shadow_stats["次序"]+=1
            return
        masked=self.rings.mask(now)
        saved={k:t for k,t in saved if k<i and not masked[k]}
        if not saved:
            self.shadow_stats["无前盘"]+=1
            return
        merged=dict(current)
        # 已经在当前组读到的同一提示，只有在遮挡时首次亮起才采用较早读数。
        for k,t in saved.items():
            if k in merged and abs(merged[k]-t)>.34:
                self.shadow_stats["跨组"]+=1
                return
            merged[k]=min(t,merged.get(k,t))
        trial=sorted(merged.items())
        if trial==current or trial[0][0]>1 or stamp-trial[-1][1]<.055:
            self.shadow_stats["重复"]+=1
            return
        step=(stamp-trial[0][1])/(i-trial[0][0])
        if (not .075<=step<=.58 or any(abs(stamp-t-(i-k)*step)>.058 for k,t in trial)
                or any(v-u<.05 for (_,u),(_,v) in zip(trial,trial[1:]))):
            self.shadow_stats["局部不符"]+=1
            return
        if len(trial)==1 or current:
            # 遮挡时记的是首个亮帧时间，恢复帧经过亮度插值，时基最多相差一帧。
            # 用这两个时间界限校验历史速度，不修改实际按键时钟。
            hi=step+max(0.,min(.065,now-stamp))/(i-trial[0][0])
            eps=min(.02,.115*step)
            matches=sum(any(step-eps<=scale*v<=hi+eps
                            for scale in (.5,1.,2.)) for v in c.history[-14:] if v>0)
            if matches<(2 if current else 1):
                self.shadow_stats["局内不符"]+=1
                return
        if c.last_target is not None and stamp+(6-i)*step-c.last_target<.36:
            self.shadow_stats["紧邻上一击"]+=1
            return
        # 只补前缀。后盘必须来自这一帧，仍由原时钟完成预测和去重。
        before=dict(current)
        c.edges=trial
        c.fired=False
        c.other_middle=c.due=None
        for k,t in trial:
            if k not in before:
                self.slot_counts[k]+=1
            if before.get(k)!=t:
                self.shadow_used+=1
        self.shadow_stats["合并"]+=1

    def _restore(self,onsets,stamp,now):
        # 必须先重新看见鼓面，再用本帧的另一个盘校验。一个暂存点永远不能独立发键。
        c=self.clock
        if not self.shadow:
            return
        if c.fast_tail:
            return self._restore_fast(onsets,stamp,now)
        if (now-self.shadow[0][1]>.92 or self.pressed_at is not None or
                self.rings.last_release>=self.shadow[0][1]):
            self.shadow.clear()
            return
        if not onsets:
            return
        saved,self.shadow=self.shadow,[]
        if len(onsets)!=1 or (not c.fired and (c.due is not None or c.edges)):
            return
        i=onsets[0]
        saved=[(k,t) for k,t in saved if k<i and not self.rings.mask(now)[k]]
        if not saved or i<2 or stamp-saved[-1][1]<.055:
            return
        step=(stamp-saved[0][1])/(i-saved[0][0])
        if not .075<=step<=.58 or any(abs(stamp-t-(i-k)*step)>.058 for k,t in saved):
            return
        if len(saved)==1 and not any(abs(step-factor*v)<min(.026,.14*step)
                for v in c.history[-14:] for factor in (.5,1.,2.)):
            return
        c.edges=saved
        c.fired=False
        c.other_middle=c.due=None
        self.shadow_used+=len(saved)
        for k,_ in saved:
            self.slot_counts[k]+=1

    def feed(self,rgb,now):
        reason=_screen(rgb)
        xy=None if reason else drum(rgb)
        if xy is not None:
            self.strict_frames+=1
            self.strict_at=now
        elif not reason:
            reason='鼓面'
            if (self.rings is not None and self.strict_frames>=2 and
                    0<=now-self.strict_at<=.64 and
                    (0<=now-self.last_beat<=.70 or self.pressed_at is not None or
                     0<=now-self.rings.last_release<=.58)):
                xy=glowing_drum(rgb,self.last_point)
                if xy is not None:
                    self.glow_frames+=1
        if xy is None:
            self._preview(rgb,now,reason)
            if self.start is not None and now-self.last<=.75:
                self.drop_hud+=1
                self.rejects[reason]+=1
                self.after_hit_loss+=int(0<=now-self.last_beat<=.70)
            return False
        if self.shadow_high is not None or self.shadow:
            if now-self.last>.46 or now<self.last:
                self.shadow.clear()
            self.shadow_high=None
        self.last_point=xy
        lane=cv2.resize(rgb[428:652],(120,14),interpolation=cv2.INTER_AREA)
        if self.rings is not None:
            beam=gold_beams(rgb) if self.beam else None
            return self.observe(lane,now,self.rings.sample(rgb,now),beam)
        return self.observe(lane,now)

    def observe(self,lane,now,arcs=None,beam=None):
        if self.start is not None:
            self.max_gap=max(self.max_gap,now-self.last)
        if self.start is None or now-self.last>.35 or now<self.last:
            keep = (self.clock.recover_pairs or self.clock.variable_layout) and .35<now-self.last<.95
            if self.start is not None:
                self._issue('断读清组',self.clock)
                self.shadow_resets+=1
            self.clock.reset(keep_speed=keep)
            self.queued=None
            if self.hold_clock is not None:
                self.hold_clock.reset(keep_speed=keep)
            if not keep:
                self.pair_streak = 0
                self._set_pairs(self.fixed_pairs)
            self.high[:]=False
            self.start=now
        gap=now-self.last
        self.last=now
        edge,core=lane_features(lane)
        # 叉号盘的中心为黑色，不能因相邻唱片的光晕触发。
        colored=(core.max(1)>112) & (np.ptp(core,axis=1)>23)
        bright=(edge[:,0]>138)&(edge[:,1]>119)&colored
        if beam is not None:
            extra=beam & colored & ~bright & ~self.high
            self.extra_beams+=int(extra.sum())
            bright |= beam & colored
        rising=bright & ~self.high
        self.high=bright | (self.high & (edge[:,0]>112) & (edge[:,1]>98))
        rings=self.rings
        if arcs is not None:
            rising &= ~rings.mask(now)
            if self.pressed_at is not None or now-rings.last_release<.24:
                rising[5:]=False
            elif now-rings.last_release < .52:
                # 蓝环结束后末两盘可能再亮一次。保留下一组先亮的前盘，
                # 只有同步看到靠近末盘的连续提示才允许用反馈补按。
                recent=[i for i,t in self.clock.edges if t>=rings.last_release-.45 and i<5]
                if len(recent)<2 or recent[-1]<3:
                    rising[5:]=False
        self._filter(rising, now)
        prev=self.previous
        self.previous=edge[:,0]
        # 卡顿恢复时，上一组速度仍有效，保留眼前的第二、三次提示。
        if now-self.start<.12 and self.clock.variable_layout and self.clock.history:
            rising[6]=False
        elif now-self.start<.12 and self.clock.recover_pairs and self.clock.history:
            rising[[0,1,3,5,6]]=False
        elif now-self.start<.12:
            return False
        onsets=np.flatnonzero(rising[:6]).tolist()
        simultaneous=len(onsets)>1
        if rings is not None and len(onsets)==2:
            self.simultaneous+=1
            onsets=self._separate_groups(onsets,now)
        stamp=now
        if len(onsets)==1:
            self.slot_counts[onsets[0]] += 1
        if len(onsets)==1 and not simultaneous and prev is not None and 0<gap<.27:
            i=onsets[0]
            if prev[i]<138 and edge[i,0]>138 and (beam is None or not beam[i]):
                stamp-=(min(gap,.065) if rings is not None else gap)*(edge[i,0]-138)/(edge[i,0]-prev[i])
        clock=self.clock
        if rings is not None:
            if self.shadow:
                if arcs is not None and np.any(arcs[:6]):
                    self.shadow.clear()
                else:
                    self._restore(onsets,stamp,now)
            clock.last_hold_end=now if self.pressed_at is not None else rings.last_release
            # 只统计同一组有前盘和尾盘证据的情况，孤立的第六盘不算漏组。
            if (len(onsets)==1 and onsets[0]<=1 and not clock.fired and clock.due is None
                    and len(clock.edges)>=2 and clock.edges[-1][0]>=4
                    and clock.edges[0][0]<=3):
                self._issue("换组",clock)
                self.incomplete+=1
                self.incomplete_shapes["".join(str(j+1) for j,t in clock.edges)]+=1
        if (rings is not None and len(onsets)==1 and onsets[0]<=1
                and not clock.fired and clock.due is not None and len(clock.edges)>=3
                and clock.edges[-1][0]>=4 and .070 < clock.due-now <= .60):
            # 同类的两组点按也会重叠。只保存已经可靠拟合的末拍，
            # 后续读到的新组仍然实时更新自己的速度和提示位置。
            self.queued=copy(clock)
            self.queued.edges=clock.edges[:]
            self.overlaps+=1
        # 快速换盘时多读一帧，避免第五盘刚亮就阻塞等待、错过第六盘的校时。
        horizon=min(self.horizon,.032) if clock.variable_layout else self.horizon
        if clock.fast_tail:
            clock.sent_before=self.sent
            # 常规单盘、已有预测和长按继续走原流程。
            if (len(onsets) == 2 or rising[6]) and not clock.fired:
                onsets = self._recover_close_pair(onsets, bool(rising[6]), now)
            if (len(onsets)==1 and onsets[0]<=1 and not clock.fired and clock.edges
                    and clock.edges[-1][0]<4 and clock.due is None
                    and (clock.edges[-1][0]>=3 or (onsets[0]==0 and now-clock.edges[-1][1]>.35))):
                self._issue("前盘中断",clock)
        hit=clock.update(now,onsets,bool(rising[6]),stamp,horizon)
        if rings is not None:
            hit=self._select_beat(now,hit)
        if hit and not self.want_hold:
            self._learn_group()
        self.taps+=int(hit)
        return hit

    def _select_beat(self,now,tap_hit):
        rings=self.rings
        tap,hold=self.clock,self.hold_clock
        if self.queued is not None:
            saved=self.queued
            if now>saved.due+.145 or tap_hit:
                self.queued=None
            elif now>=saved.due-self.horizon:
                self.queued=None
                saved.last_target=saved.due+saved.lead
                saved.reason="预测"
                tap.last_target=saved.last_target
                tap.last_hit=now
                tap.history.append(saved.observed)
                tap_hit=True
                tap=saved
        prior=hold.edges[:]
        long_hit,cues=hold.advance(rings,now,self.fixed_pairs,self.horizon)
        for i,t in cues:
            self.slot_counts[i]+=1
            if i==0 and not tap.fired and tap.edges:
                self.overlaps+=1
                self._issue("蓝环交叠",tap)
            # 蓝环有时先亮一下外沿，撤回同槽同一时刻的点按候选。
            # 前一组的其他亮点和它已经排好的按键时间仍然有效。
            if not tap.fired and any(j==i and abs(u-t)<.115 for j,u in tap.edges):
                tap.edges[:]=[(j,u) for j,u in tap.edges if j!=i or abs(u-t)>=.115]
                tap.due=tap._estimate()
        last=rings.tracks[6]
        terminal=(last.last==now and now-last.stamp<.23 and
                  (last.confirmed or (hold.edges and not hold.fired)) and
                  self.pressed_at is None and last.stamp>self.last_beat+.23 and
                  now-rings.last_release>.15)
        if terminal and not long_hit:
            hold.reason="末盘蓝环"
            hold.fired=True
            hold.last_hit=hold.last_target=now
            long_hit=True
        if not (tap_hit or long_hit):
            return False
        if tap_hit and long_hit:
            self.conflicts+=1
        # 两组预测指向同一拍时只按一次。另一组的未到期提示继续积累。
        selected=hold if long_hit else tap
        if (self.pressed_at is not None or now-self.last_beat < .23 or
                (not long_hit and not hold.fired and hold.due is not None and
                 abs(hold.due-selected.last_target+hold.lead)<.145)):
            self.conflicts+=1
            return False
        if long_hit and not tap.fired and tap.edges:
            self._issue("长按前",tap)
        self.shadow.clear()
        self.beat_clock=selected
        self.want_hold=long_hit
        edges=prior if long_hit and hold.reason=="换组" else selected.edges
        if long_hit:
            rings.classify(edges)
        self.sources="".join(str(i+1) for i,_ in edges) or "-"
        self.last_beat=now
        return True
