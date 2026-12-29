"""从当前一排的亮起时刻估计末拍。无曲谱、音频或固定 BPM。"""
from __future__ import annotations

from statistics import median
from math import log2


class Clock:
    """各槽位依次出现，跳过的槽按实际间隔计。末盘闪光是预测失败时的兜底。"""
    def __init__(self, lead_ms: int = 65, *, recover_pairs=False):
        self.lead = max(-0.06, min(0.15, lead_ms / 1000))
        self.recover_pairs = recover_pairs
        self.variable_layout = False
        self.repair_tail = False
        self.mixed = False
        self.robust = False
        self.six_guarded = 0
        self.consensus_hits = 0
        self.short_hits = 0
        self.even_tail = self.fast_tail = False
        self.even_confirmed = self.final_three_hits = 0
        self.local_hits = 0
        self.span_hits = 0
        self.sent_before = 0
        self.rejections = []
        self.fit_kind = ""
        self.corrected_starts = 0
        self.middle_repairs = 0
        self.premature_six = 0
        self.sparse_repairs = 0
        self.split_starts = 0
        self.last_hold_end = -100.
        self.from_late_start = False
        self.tail_hits = 0
        self.rescued = 0
        self.reset()

    def reset(self, *, keep_speed=False):
        self.edges = []
        self.other_middle = None
        self.due = None
        self.fired = False
        self.last_frame = None
        self.reason = ""
        if not keep_speed:
            self.last_hit = -10.0
            self.last_target = None
            self.history = []

    @property
    def fixed_mixed(self):
        return self.mixed and self.recover_pairs and not self.variable_layout

    def _check_middle(self, stamp):
        """固定三盘的中间亮点可能重复。第五盘到达后才决定哪次属于这一组。"""
        if (not (self.fixed_mixed or self.robust) or self.fired or
                [i for i,t in self.edges] != [0,2]):
            return
        a,mid = self.edges[0][1],self.edges[1][1]
        center=(a+stamp)*.5
        if self.other_middle is not None and abs(self.other_middle-center)<min(.065,abs(mid-center)):
            self.edges[1]=(2,self.other_middle)
            self.middle_repairs+=1
        elif self.fixed_mixed and abs(mid-center)>.090 and len(self.history)>=3:
            # 只有第 1、5 盘间隔符合已验证的速度时才允许跳过中间提示。
            dt=(stamp-a)*.25
            if not .095<=dt<=.70:
                return
            refs=[p*2**round(log2(dt/p)) for p in self.history[-12:]]
            if (abs(median(refs)-dt)<min(.016,dt*.09) and
                    sum(abs(p-dt)<min(.016,dt*.09) for p in refs)>=3):
                self.edges.pop()
                self.middle_repairs+=1

    def _early_six(self, stamp):
        """第六盘尚未到时的闪光不应截断本组。按本组前盘间隔判断，允许换速。"""
        if not self.variable_layout or self.fired or len(self.edges)<2:
            return False
        i,a=self.edges[0]
        j,b=self.edges[-1]
        if not i<j<4:
            return False
        dt=(b-a)/(j-i)
        if not .075<=dt<=.75 or any(abs(t-a-(k-i)*dt)>.045 for k,t in self.edges):
            return False
        if j-i==1:
            # 相邻两点的计时误差会在远处放大，须再由历史速度确认。
            refs=[p*2**round(log2(dt/p)) for p in self.history[-12:]]
            near=[p for p in refs if abs(p-dt)<min(.027,.18*dt)]
            if len(near)<2:
                return False
            dt=median(near)
        return b+(5-j)*dt-stamp > max(.100,dt*.45)

    def _pair_target(self, events):
        """上一组击打时首盘被遮挡，利用两次后续亮起和本局已确认的间隔恢复。"""
        if (not self.recover_pairs or len(self.history) < 3 or self.last_target is None
                or [slot for slot,_ in events] != [2,4]):
            return None
        middle, end = events[0][1], events[1][1]
        if not .12 <= end-middle <= 1.40:
            return None
        # 下一组可能立即亮起，也可能晚一个上一组的间隔。使用两个实测亮点
        # 交叉核对历史间隔，卡顿后只用时间可信的末个亮点校正预测。
        options=[]
        for rest in (0., 2*self.history[-1]):
            start=self.last_target+rest
            step=(end-start)/2
            if not .19 <= step <= 1.4:
                continue
            samples=[p*2**round(log2(step/p)) for p in self.history[-12:]]
            interval=median(samples)
            error_mid=middle-start-interval
            error_end=end-start-2*interval
            if -.095 <= error_mid <= .175 and abs(error_end)<=.105:
                options.append((abs(error_mid)+abs(error_end),interval,error_mid))
        if not options:
            return None
        _,interval,error_mid=min(options)
        self.observed=interval/2
        corrected=(middle+end)/2+1.5*interval if abs(error_mid)<.075 else end+interval
        return corrected-self.lead

    def _tail_fit(self, events):
        """漏读开头、前盘迟到或中途变速时，用末段与本局已经验证的速度核对。"""
        if not self.repair_tail or len(events)<2 or len(self.history)<2:
            return None
        (i,a),(j,b)=events[-2:]
        if j<4 or i==j or (j-i==1 and j<5):
            return None
        dt=(b-a)/(j-i)
        if not .072 <= dt <= .74:
            return None
        samples=[p*2**round(log2(dt/p)) for p in self.history[-14:]]
        near=[p for p in samples if abs(p-dt)<=min(.028,.16*dt)]
        if len(near)<2:
            return None
        step=median(near)
        # 孤立的尾盘反馈不能作为时钟。相邻两盘时还要求历史速度集中。
        if j-i==1 and (len(near)<min(3,len(samples)) or
                median(abs(p-step) for p in near)>.016):
            return None
        target=b+(6-j)*step
        implied=[t+(6-k)*step for k,t in events]
        agree=[v for v in implied if abs(v-target)<.069]
        if len(agree)<2 or (len(events)>=5 and len(agree)<3):
            return None
        self.observed=step
        self.adjusted=True
        self.from_tail=True
        return median(agree)-self.lead

    def _late_start(self, events):
        """首盘被击打特效遮住时，检查可信的后两盘是否指向同一个更晚的目标。"""
        if not self.mixed or len(self.history)<3 or len(events)<3:
            return None
        (i,a),(j,b)=events[-2:]
        if j<4 or i<2 or j<=i:
            return None
        dt=(b-a)/(j-i)
        if not .075<=dt<=.72:
            return None
        # 三个亮点本身在一条直线上时优先承认变速。
        if len(events)==3 and abs(events[0][1]+(i-events[0][0])*(b-events[0][1])/(j-events[0][0])-a)<.009:
            return None
        refs=[p*2**round(log2(dt/p)) for p in self.history[-14:]]
        near=[p for p in refs if abs(p-dt)<min(.029,dt*.17)]
        if (len(near)<3 and self.variable_layout and [k for k,t in events]==[0,3,4]
                and len(refs)>=4):
            # 只有 1、4、5 盘时，第 4 盘晚一帧就会显著影响外推。
            # 从多次一致的局内速度恢复，且首盘必须单独表现为明显迟到。
            cohort=[p for p in refs if abs(p-dt)<min(.044,.26*dt)]
            if len(cohort)>=max(4,len(refs)*.6):
                step=median(cohort)
                lag=events[0][1]+4*step-b
                if (.115<lag<.45 and median(abs(p-step) for p in cohort)<.009
                        and abs(dt-step)<.043):
                    self.observed=step
                    self.from_late_start=self.adjusted=True
                    self.sparse_repairs+=1
                    return b+2*step+(a+step-b)*.25-self.lead
        if len(near)<3:
            return None
        step=median(near)
        if median(abs(v-step) for v in near)>.013:
            return None
        implied=[t+(6-k)*step for k,t in events]
        anchor=median(implied[-2:])
        if abs(implied[-1]-implied[-2])>.046 or not .085<implied[0]-anchor<.48:
            return None
        agree=[v for v in implied if abs(v-anchor)<.060]
        if len(agree)<max(2,len(events)-2) or min(implied)<anchor-.070:
            return None
        self.observed=step
        self.from_late_start=self.adjusted=True
        return median(agree)-self.lead

    def _guard_six(self, stamp):
        """前三个以上亮点已能确定末拍时，不让一次异常第六盘推翻它。"""
        if (not self.robust or self.due is None or self.fired or len(self.edges)<3
                or self.edges[-1][0]!=4):
            return False
        target=self.due+self.lead
        step=self.observed
        if not .072<=step<=.76 or abs(stamp+step-target)<=max(.085,min(.125,.30*step)):
            return False
        agree=[k for k,t in self.edges if abs(t+(6-k)*step-target)<=.051]
        return len(agree)>=max(3,len(self.edges)-1) and agree[-1]==4 and agree[0]<=2

    def _consensus(self, events):
        """仅在常规预测失败时使用。允许一个异常点，不能从孤立尾盘补按。"""
        n=len(events)
        if not self.robust or n<4 or events[-1][0]<4:
            return None
        candidates=[]
        for reject in range(n):
            kept=events[:reject]+events[reject+1:]
            if kept[-1][0]<4 or kept[-1][0]-kept[0][0]<2:
                continue
            # 用同组的实际间距拟合。三个点需要本局速度作证，四个点可独立确认变速。
            x=sum(k for k,t in kept)/len(kept)
            y=sum(t for k,t in kept)/len(kept)
            slope=sum((k-x)*(t-y) for k,t in kept)/sum((k-x)**2 for k,t in kept)
            if not .072<=slope<=.76:
                continue
            refs=[p*2**round(log2(slope/p)) for p in self.history[-16:] if p>0]
            close=[p for p in refs if abs(p-slope)<min(.023,.14*slope)]
            steps=[]
            if len(close)>=3:
                anchor=median(close)
                if median(abs(v-anchor) for v in close)<.014:
                    steps.append((anchor,.052))
            if len(kept)>=4 and kept[-1][0]-kept[0][0]>=3:
                steps.append((slope,.031))
            for step,limit in steps:
                inferred=[t+(6-k)*step for k,t in kept]
                target=median(inferred)
                err=max(abs(v-target) for v in inferred)
                k,t=events[reject]
                deviation=abs(t+(6-k)*step-target)
                if err>limit or not .078<deviation<.52:
                    continue
                if not -.095<=target-self.lead-events[-1][1]<=1.55:
                    continue
                # 三个提示完全吻合、一个迟到时，避免最末点把直线整体拉偏。
                score=err+4*median(abs(v-target) for v in inferred)
                candidates.append((score,target,step))
        if not candidates or max(t for _,t,_ in candidates)-min(t for _,t,_ in candidates)>.066:
            return None
        _,target,self.observed=min(candidates)
        self.adjusted=True
        self.fit_kind="多盘复核"
        return target-self.lead

    def _through_four(self, events):
        """预备 1、2、4 盘等连续证据。看到第五或第六盘后必须重新估计。"""
        if not self.robust or len(events)<3 or events[-1][0]!=3 or len(self.history)<4:
            return None
        i,a=events[0]
        dt=(events[-1][1]-a)/(3-i)
        if not .085<=dt<=.70:
            return None
        refs=[p*2**round(log2(dt/p)) for p in self.history[-14:] if p>0]
        near=[p for p in refs if abs(p-dt)<min(.015,.08*dt)]
        if len(near)<3:
            return None
        step=median(near)
        implied=[t+(6-k)*step for k,t in events]
        if max(implied)-min(implied)>.045:
            return None
        self.observed=step
        self.adjusted=True
        self.fit_kind="前盘复核"
        return median(implied)-self.lead

    def _final_three(self, events):
        """仅对两种指定的换盘组合，用末三盘和本局速度交叉校时。"""
        if not self.robust or len(self.history)<3 or len(events)<3:
            return None
        shape=tuple(k for k,t in events)
        if self.even_tail and shape in ((0,1,3,5),(1,3,5)):
            limit=.060
        elif self.fast_tail and len(shape)>=4 and shape[-3:]==(3,4,5):
            # 第三盘被遮住时，仍有前盘和连续三个尾盘。只用后面三个校时。
            limit=.050
        else:
            return None
        tail=events[-3:]
        dt=(tail[-1][1]-tail[0][1])/(tail[-1][0]-tail[0][0])
        if not .075<=dt<=.62:
            return None
        refs=[p*2**round(log2(dt/p)) for p in self.history[-16:] if p>0]
        matches=[p for p in refs if abs(p-dt)<=min(.023,.145*dt)]
        if len(matches)<3:
            return None
        step=median(matches)
        if median(abs(v-step) for v in matches)>.012:
            return None
        goals=[t+(6-k)*step for k,t in tail]
        if max(goals)-min(goals)>min(limit,.34*step):
            return None
        target=median(goals)
        if self.last_target is not None and target-self.last_target<.35:
            return None
        if not -.055<=target-self.lead-tail[-1][1]<=.62:
            return None
        return target-self.lead,step

    def _local_even(self, events):
        # 第四首简单的混合布局。速度变化时，局部三个等距亮点比旧速度更可靠。
        if not self.even_tail or tuple(k for k,_ in events) not in ((0,1,3,5),(1,3,5)):
            return None
        a,b,c=(t for _,t in events[-3:])
        step=(c-a)/4
        if not .095<=step<=.52 or abs(2*b-a-c)>min(.079,.35*step):
            return None
        if len(events)==4 and abs(events[0][1]+step-a)>min(.13,.55*step):
            return None
        target=c+step
        if self.last_target is not None and target-self.last_target<.40:
            return None
        return target-self.lead,step

    def _fast_span(self, stamp):
        """第五首困难。中间读数明显滞后时，用首尾两点和局内速度复核。"""
        if (not self.fast_tail or not self.robust or self.fired or self.due is not None
                or len(self.edges)!=2 or [k for k,_ in self.edges]!=[0,1]
                or self.last_target is None or len(self.history)<3):
            return None
        start,late=self.edges[0][1],self.edges[1][1]
        step=(stamp-start)/5
        # 要求第二盘读数明显迟到、末两次观测仍相隔约一格。
        # 正常的第 1、2 盘之后出现的提前闪光仍交给原过滤器。
        if (not .075<=step<=.175 or not .54*step<=stamp-late<=1.46*step
                or stamp-self.last_hold_end<.48 or start<self.last_target-.14):
            return None
        speeds=[p*2**round(log2(step/p)) for p in self.history[-16:] if p>0]
        near=[p for p in speeds if abs(p-step)<=min(.012,.115*step)]
        if len(near)<3:
            return None
        speed=median(near)
        if median(abs(v-speed) for v in near)>.009 or abs(5*speed-(stamp-start))>.048:
            return None
        target=stamp+speed
        if target-self.last_target<.40 or target-self.lead<stamp-.035:
            return None
        return speed

    def _estimate(self):
        self.fit_kind=""
        due=self._normal_fit()
        if due is not None or not self.robust:
            return due
        if self.edges and self.edges[-1][0]==3:
            return self._through_four(self.edges)
        due=self._consensus(self.edges)
        if due is not None:
            return due
        confirmed=self._final_three(self.edges)
        if confirmed is None:
            confirmed=self._local_even(self.edges)
        if confirmed is None:
            return None
        due,self.observed=confirmed
        self.adjusted=True
        self.fit_kind="末三盘"
        return due

    def _normal_fit(self):
        # 末段只用当前轮的真实亮起时刻，中途变速后不会沿用上一轮的速度。
        self.adjusted=False
        self.from_tail=False
        self.from_late_start=False
        events = self.edges[-6:]
        if len(events)==2:
            if (self.variable_layout or (self.mixed and [k for k,t in events]==[2,4])) and len(self.history)>=2:
                # 有些组合只留下两个可见亮点。必须跨盘且与至少两次实测速度相符。
                (i,a),(j,b)=events
                if j>=4 and j-i>=2 and .075<=(b-a)/(j-i)<=.78:
                    dt=(b-a)/(j-i)
                    refs=[p*2**round(log2(dt/p)) for p in self.history[-10:]]
                    near=[p for p in refs if abs(p-dt)<=min(.026,.13*dt)]
                    if len(near)>=2:
                        self.observed=median(near)
                        return b+(6-j)*self.observed-self.lead
            if self.recover_pairs and [i for i,_ in events]==[0,4] and len(self.history)>=3:
                # 第三盘漏读，只在第五盘的到达时间与历史速度相符时推算。
                dt = (events[1][1] - events[0][1]) / 4
                if .095 <= dt <= .7:
                    samples = [p*2**round(log2(dt/p)) for p in self.history[-12:]]
                    anchor = median(samples)
                    if abs(dt-anchor) < min(.016, anchor*.09):
                        self.observed = anchor
                        return events[1][1] + 2 * anchor - self.lead
            if self.recover_pairs and [i for i,_ in events]==[0,2] and len(self.history)>=3:
                if self.fixed_mixed and (self.other_middle is not None or
                        -.65<=events[0][1]-self.last_hold_end<=.85):
                    # 松开长按时的余光尤其容易被错认为第三盘，等第五盘校验。
                    return None
                # 两个提示的间距与本局已验证的速度相符时，暂存预测。
                # 第三个提示正常出现后立即用三个实测点更新。
                spacing=events[1][1]-events[0][1]
                if .19<=spacing<=1.4:
                    samples=[p*2**round(log2(spacing/p)) for p in self.history[-12:]]
                    interval=median(samples)
                    if abs(spacing-interval)<min(.06,interval*.13):
                        self.observed=interval/2
                        return (events[1][1]+events[0][1])/2+2.5*interval-self.lead
            candidate=self._pair_target(events)
            return candidate if candidate is not None else self._tail_fit(events)
        if len(events)<3 or events[-1][0]<4:
            return None
        corrected=self._late_start(events)
        if corrected is not None:
            return corrected
        # 相邻两组交叠时，上一拍的按键动画会让下一组首盘被晚读。
        # 若后两个亮点均与历史节奏匹配，不把偏晚的首盘拿来推算整组速度。
        if (self.recover_pairs and self.last_target is not None
                and [i for i,_ in events]==[0,2,4]
                and abs(events[0][1]-self.last_target)<.30
                and abs(events[2][1]-2*events[1][1]+events[0][1])>.045):
            corrected=self._pair_target(events[1:])
            if corrected is not None:
                self.adjusted=True
                return corrected
        intervals = [(t2-t1)/(i2-i1) for k,(i2,t2) in enumerate(events)
                     for i1,t1 in events[:k] if i2>i1]
        if not intervals:
            return None
        dt = median(intervals)
        if not .045 <= dt <= 1.3:
            return None
        # 拟合本组的节拍间隔，参考已经观测过的同速、半速和倍速，减少掉帧误差。
        xbar = sum(i for i,_ in events) / len(events)
        tbar = sum(t for _,t in events) / len(events)
        dt = sum((i-xbar)*(t-tbar) for i,t in events) / sum((i-xbar)**2 for i,_ in events)
        if dt<.045 or dt>1.3:
            return None
        err = max(abs(t-tbar-(i-xbar)*dt) for i,t in events)
        if err > max(.078,dt*.19):
            # 掉帧使某个采样偏离时，只接受与历史节拍一致的多点推算。
            recovered=self._tail_fit(events)
            if recovered is not None:
                return recovered
            if len(self.history)<4:
                return None
            candidates = [p * 2**round(log2(dt/p)) for p in self.history[-16:]]
            anchor=median(candidates)
            implied=[t+(6-i)*anchor for i,t in events]
            center=median(implied)
            close=[v for v in implied if abs(v-center)<.065]
            required=max(2,len(events)-(1 if self.robust else 2))
            if len(close)<required or max(abs(v-center) for v in implied)>.20:
                return None
            self.observed=anchor
            return median(close)-self.lead
        near = []
        for old in self.history[-20:]:
            sample = old * 2**round(log2(dt/old))
            if abs(sample-dt) < max(.016,dt*.105):
                near.append(sample)
        self.observed = dt
        if len(near)>=2:
            dt = .25*dt+.75*median(near)
        return tbar+(6-xbar)*dt-self.lead

    def update(self, now, onsets, flash, onset_time=None, horizon=0.0):
        if self.last_frame is not None and (now < self.last_frame or now-self.last_frame > .35):
            self.reset(keep_speed=self.recover_pairs and .35 < now-self.last_frame < .95)
        self.last_frame = now
        span=None
        if len(onsets)==1:
            slot = onsets[0]
            stamp=now if onset_time is None else onset_time
            if self.variable_layout and not self.fired:
                span=self._fast_span(stamp) if slot==5 and self.fast_tail else None
                if span is not None:
                    # 只撤销异常的中间读数。后续按原有的双点预测、按键保护和长按互斥处理。
                    self.edges.pop()
                elif slot==5 and self._guard_six(stamp):
                    self.six_guarded+=1
                    slot=None
                elif slot==5 and self._early_six(stamp):
                    trial=self.edges+[(5,stamp)]
                    if (self.even_tail and self.due is None and
                            self._final_three(trial) is not None):
                        self.even_confirmed+=1
                    elif self.even_tail and self.due is None and self._local_even(trial) is not None:
                        # 暂存预测，不提前写入第六盘。若第五盘出现，立即由新实测重算。
                        self.due,self.observed=self._local_even(trial)
                        self.adjusted=True
                        self.fit_kind="偶数盘变速"
                        self.even_confirmed+=1
                        slot=None
                    else:
                        if (self.even_tail or self.fast_tail) and len(self.rejections)<6:
                            shape=''.join(str(i+1) for i,t in trial)
                            spans='/'.join(str(round((v-u)*1000)) for (_,u),(_,v) in zip(trial,trial[1:]))
                            prefix=f"按键{self.sent_before}后 " if self.fast_tail else ""
                            self.rejections.append(f"{prefix}{shape} 间隔{spans}ms 有预测{int(self.due is not None)}")
                        self.premature_six+=1
                        slot=None
                elif (slot==5 and self.even_tail and self.due is None and
                      self.edges and self.edges[-1][0]==5 and
                      self._final_three(self.edges[:-1]+[(5,stamp)]) is not None):
                    self.edges.pop()
                    self.even_confirmed+=1
                elif (slot in (2,3,4) and self.edges and self.edges[-1][0]==5
                      and self.due is None and len(self.edges)<=2
                      and (len(self.edges)==1 or self.edges[0][0]<slot)):
                    # 孤立的尾盘没有形成可靠预测，后续前盘到达时允许撤销。
                    self.edges.pop()
                    self.premature_six+=1
            if slot is None:
                onsets=[]
        if len(onsets)==1:
            if (self.fixed_mixed or self.robust) and not self.fired:
                if slot==0 and self.due is None and [i for i,t in self.edges]==[2]:
                    self.edges.clear()
                    self.middle_repairs+=1
                elif slot==2 and [i for i,t in self.edges]==[0,2] and stamp-self.edges[1][1]>.055:
                    self.other_middle=stamp
                    self.due=None
                elif slot==4:
                    self._check_middle(stamp)
            # 快速段最后一拍可能和下一组首盘在同一帧。先兑现有效预测，
            # 同时保留新组起点，避免清空旧组时漏掉末拍。
            if (slot<=1 and self.edges and self.edges[-1][0]>=4 and
                    not self.fired and self.due is not None and now-self.last_hit>=.35
                    and -.070 <= now-self.due <= .145):
                self.history.append(self.observed)
                self.last_target=self.due+self.lead
                self.edges=[(slot,now if onset_time is None else onset_time)]
                self.other_middle=None
                self.due=None
                self.reason="换组"
                self.last_hit=now
                return True
            missing_start=(self.recover_pairs and slot==2 and self.fired
                           and self.last_target is not None and now-self.last_target>.15)
            if (self.variable_layout and self.fired and
                    (slot in (2,3) or (slot==4 and self.repair_tail)) and
                    self.last_target is not None and now-self.last_target>.15):
                # 动态换盘时，首两张可能都为叉号。单独一个尾盘不触发按键。
                missing_start=True
            # 上组仅采到一两个亮点时也要接受下一组的首盘，
            # 避免用上一组的残余时间推算本组。
            new_group=(slot==0 and self.edges and self.edges[-1][0]<=2
                       and now-self.edges[-1][1]>.35)
            if self.edges and (new_group or missing_start or now-self.edges[-1][1]>2.5 or
                               (slot<=1 and self.edges[-1][0]>=3)):
                self.edges.clear()
                self.other_middle=None
                self.due=None
                self.fired=False
            if not self.edges or (slot>self.edges[-1][0] and now-self.edges[-1][1]>.038):
                if slot==0:
                    self.other_middle=None
                self.edges.append((slot,stamp))
                if span is None:
                    self.due=self._estimate()
                else:
                    self.observed=span
                    self.due=stamp+span-self.lead
                    self.adjusted=True
                    self.from_late_start=self.from_tail=False
                    self.fit_kind="首尾复核"
        if self.fired or now-self.last_hit<.35:
            return False
        if self.due is not None and -horizon <= now-self.due <= .145:
            self.reason="预测"
            self.history.append(self.observed)
            self.last_target=self.due+self.lead
            if len(self.edges)==2 or self.adjusted:
                self.rescued+=1
            if getattr(self, 'from_tail', False):
                self.tail_hits+=1
            if self.from_late_start:
                self.corrected_starts+=1
            self.consensus_hits+=int(self.fit_kind=="多盘复核")
            self.short_hits+=int(self.fit_kind=="前盘复核")
            self.final_three_hits+=int(self.fit_kind=="末三盘")
            self.local_hits+=int(self.fit_kind=="偶数盘变速")
            self.span_hits+=int(self.fit_kind=="首尾复核")
        elif (flash and self.edges and self.edges[-1][0]>=2 and now-self.edges[-1][1]<2.5
              and (self.due is None or self.due - now <= .07)):
            self.reason="末盘"
            self.last_target=now
        else:
            return False
        self.fired=True
        self.last_hit=now
        return True


class HoldClock(Clock):
    """仅接收经连续两帧以上证实的蓝环。点按与长按可以同时向末盘移动。"""
    def _estimate(self):
        if len(self.edges) != 2:
            return super()._estimate()
        self.adjusted=False
        (i,t),(j,u)=self.edges
        if j<4 or j-i<2:
            return None
        dt=(u-t)/(j-i)
        if not .075 <= dt <= .78:
            return None
        self.observed=dt
        return u+(6-j)*dt-self.lead

    def advance(self, rings, now, fixed_pairs, horizon):
        # 以蓝环最初出现的时间计拍。等待少量进度确认后再送进时钟，
        # 不把同一圈的蓝光、白光分别当成两次提示。
        cues=[]
        for i,track in enumerate(rings.tracks[:6]):
            if fixed_pairs and i%2:
                continue
            if track.confirmed and track.last==now and not track.accepted:
                track.accepted=True
                cues.append((i,track.origin))
        hit=False
        if not cues:
            hit=self.update(now,[],False,None,horizon)
        for i,t in sorted(cues,key=lambda x:x[1]):
            if (self.fired and t>self.last_target+.075 and
                    (not self.edges or i<=self.edges[-1][0])):
                self.reset(keep_speed=True)
            if self.update(now,[i],False,t,horizon):
                hit=True
                break
        return hit, cues
