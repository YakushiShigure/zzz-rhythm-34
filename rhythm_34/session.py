"""选曲、演出及结算。纯决策层，任何操作前由宿主复核焦点。"""
from __future__ import annotations

from .plan import Action, Chart, Plan, TOTAL, title
from .selection import read_menu, START_XY
from .vision import Reader, result_exit

WAIT = Action("wait", "")


class Session:
    def __init__(self, start: float, *, lead_ms=65, selected_chart: Chart | None = None):
        self.plan=Plan(selected_chart=selected_chart)
        self.single_finished=False
        self.run_start=start
        self.best={}
        self.coverage={}
        self.active_lead=lead_ms
        self.last_result=None
        self.count_retries=0
        self.phase="menu"
        self.entered=start
        self.launch_menu=None
        self.click_time=0
        self.start_clicks=0
        self.rescans=0
        self.check_after=0
        self.stable=0
        self.menu=None
        self.ready=start
        self.lead=lead_ms
        self.reader=Reader(lead_ms)
        self.last_check=-1
        self.started=None
        self.returned=False
        self.rounds=0
        self.initial_exit=0
        self.bad_since=None
        self.bad_frames=0
        self.locked_since = None
        self.regressed_since = None
        self.completed = None
        self.rank_wait_until = 0.

    def _choose_lead(self, chart, attempt):
        # 先尝试两个常用提前量。后续只参考同一曲目同一难度的历史。
        best = self.best.get(chart)
        # 发出的按键都获得了优秀，剩下的主要是漏按。保留已验证的时机。
        if best and self.coverage.get(chart,False):
            return best[1]
        if attempt <= 2 or best is None:
            return self.lead + (0, -35, 25, -60)[(attempt-1) % 4]
        shift = (-15, 15, 0, -32, 32, 0)[(attempt-3) % 6]
        return max(-20, min(120, best[1] + shift))

    def record_counts(self, counts):
        chart = self.plan.pending
        if not chart or not counts:
            self.plan.zero_hits = 0
            return
        good, miss = counts
        self.plan.zero_hits = self.plan.zero_hits + 1 if good == 0 else 0
        ratio = good / (good + miss)
        if ratio > self.best.get(chart, (0, 0))[0]:
            self.best[chart] = (ratio, self.active_lead)
            self.coverage[chart] = chart[0]>=2 and 0<good==self.reader.sent and miss>0

    def change(self, phase, now, settle=0.0):
        self.phase=phase
        self.entered=now
        self.ready=now+settle
        self.stable=0
        self.menu=None

    def _return_to_menu(self, now, delay):
        # 仅演奏后的结算分支会到这里。启动时残留的结算页不计入本局。
        if self.plan.selected_chart is not None:
            self.single_finished=True
            self.change("return",now,.5)
            return
        # 最后一项仅依据选曲页判定。即使结算数字误读也给评级留出刷新时间。
        final=len(self.plan.confirmed)==TOTAL-1 and self.plan.pending is not None
        self.rank_wait_until=now+5.4 if final else 0.
        self.change("return",now,.5 if final else delay)

    def _loading_step(self, image, now):
        """只在同一可演奏的选曲画面持续存在时补点，转场中不连击。"""
        if now-self.entered > 26:
            return Action("stop","未识别到演奏界面，请检查教学或弹窗")
        if now-self.click_time < 4.0 or now < self.check_after:
            return WAIT
        self.check_after=now+.13
        menu=read_menu(image)
        if menu is None:
            self.menu=None
            self.stable=0
            return WAIT
        self.stable=self.stable+1 if menu==self.menu else 1
        self.menu=menu
        if self.stable<3:
            return WAIT
        key=self.plan.pending
        if key is None or self.launch_menu is None:
            return Action("stop","本局选曲信息不完整")
        if menu!=self.launch_menu:
            # 切换动画可能暂时展示默认曲目。按最新评级重新选曲，取消未开局的计数。
            self.rescans+=1
            if self.rescans>2:
                return Action("stop","开始前选曲状态多次变化，请检查是否有其他操作")
            self.plan.attempts[key]-=1
            self.rounds-=1
            self.plan.pending=self.plan.target=None
            self.change("menu",now,.45)
            return Action("rescan","选曲或评级发生变化，重新扫描")
        allowed = (key==self.plan.selected_chart if self.plan.selected_chart is not None
                   else not menu.ranks[key[0]][key[1]])
        if (menu.selected,menu.hard)!=key or not menu.unlocked[key[0]] or not allowed:
            return Action("stop","待演奏项目与选曲画面不一致")
        if self.start_clicks>=3:
            return Action("stop",f"{title(key)} 未进入演奏，已在同一选曲页尝试开始 3 次")
        self.start_clicks+=1
        self.click_time=now
        self.stable=0
        self.menu=None
        return Action("retry_start",f"{title(key)} 仍在选曲页，补点开始 {self.start_clicks-1}/2",START_XY)

    def _reader_for_chart(self):
        # 《丽都假日》简单保留验证过的固定过滤，其他关按本局提示自适应。
        paired=self.plan.pending in ((1,False),(2,False))
        mixed=bool(self.plan.pending and self.plan.pending[0]>=2)
        reader=Reader(self.active_lead,recover_pairs=paired,detect_holds=mixed)
        # 前三首保留原判定。后两首的点按会在三盘、六盘间频繁切换。
        reader.clock.robust=bool(self.plan.pending and self.plan.pending[0]>=3)
        reader.clock.even_tail = self.plan.pending==(3,False)
        reader.clock.fast_tail = self.plan.pending==(4,True)
        reader.beam=mixed
        reader.horizon=.105 if paired and not mixed else .070
        return reader

    def resume(self,now):
        if self.completed is not None:
            return
        if self.phase=='playing':
            self.reader=self._reader_for_chart()
        self.change(self.phase,now,.35)

    @property
    def interval(self):
        return .009 if self.phase in ('playing','loading') else .115

    def step(self, image, now, result_button=None, read_counts=None, *, capture_seconds=0.0):
        # 仅在下一次手动启动时由新 Session 重置完成状态。
        if self.completed is not None:
            return self.completed
        if now<self.ready:
            return WAIT
        elapsed=now-self.entered
        if self.phase=="playing":
            self.reader.max_capture=max(self.reader.max_capture,capture_seconds)
            for idx,threshold in enumerate((.12,.25,.45)):
                if capture_seconds>threshold:
                    self.reader.stalls[idx]+=1
        if capture_seconds>.45 or image is None or image.shape!=(1080,1920,3):
            # 只丢弃过期画面，不用旧截图操作。按连续失败时长而非本局已运行时长计时。
            if self.bad_since is None:
                self.bad_since=now-capture_seconds
            self.bad_frames+=1
            self.stable=self.initial_exit=0
            self.last_result=None
            if now-self.bad_since > (8 if self.phase=="loading" else 3):
                return Action("stop","持续无法取得新鲜的 1920×1080 游戏画面")
            return WAIT
        self.bad_since=None
        if self.phase in ("menu","return"):
            m=read_menu(image)
            if m is None:
                self.stable=0
                if self.phase=="menu" and not self.rounds:
                    exit_xy=result_exit(image)
                    self.initial_exit=self.initial_exit+1 if exit_xy else 0
                    if self.initial_exit==3:
                        self.change("return",now,3.2)
                        return Action("back","从结算页返回选曲",exit_xy)
                if elapsed>14:
                    return Action("stop","请从满格音浪大作战的选曲页启动，确认界面无遮挡")
                return WAIT
            self.initial_exit=0
            self.stable=self.stable+1 if m==self.menu else 1
            self.menu=m
            if self.stable<3:
                if elapsed>16:
                    return Action("stop","选曲页未稳定")
                return WAIT
            # 结算动画期间可能暂时看不到上局成绩或已解锁的唱片。
            lost = (sum(m.unlocked) < sum(self.plan.opened)
                    or any(not m.ranks[i][h] for i,h in self.plan.confirmed))
            if lost:
                if self.regressed_since is None:
                    self.regressed_since = now
                if now - self.regressed_since < 2.0:
                    return WAIT
            self.regressed_since = None
            if (self.phase=="return" and now<self.rank_wait_until and
                    sum(sum(pair) for pair in m.ranks)<TOTAL):
                return WAIT
            action=self.plan.step(m, single_finished=self.single_finished)
            if action.kind=="done":
                self.completed=action
                self.launch_menu=None
                self.reader.queued=None
                self.reader.cancel_press()
                self.change("done",now)
                return action
            if action.kind == "locked":
                if self.locked_since is None:
                    self.locked_since = now
                if now - self.locked_since < 9.0:
                    return WAIT
                return Action("stop", action.label + "，请检查游戏内解锁条件")
            self.locked_since = None
            if now-self.run_start >= 5400 and action.kind not in ("done","stop"):
                if self.plan.selected_chart is not None:
                    return Action("stop","已达到运行时限，请重新启动选择模式")
                return Action("stop",f"已运行 90 分钟，还有 {len(self.plan.remaining)} 项未达 S+，可重新启动继续")
            if action.kind=="start":
                self.rank_wait_until=0.
                self.launch_menu=m
                self.start_clicks=1
                self.click_time=now
                self.active_lead=self._choose_lead(self.plan.target,self.plan.attempts[self.plan.target])
                self.reader=self._reader_for_chart()
                self.last_result=None
                self.count_retries=0
                self.bad_frames=0
                self.started=now
                self.rounds+=1
                self.returned=False
                self.change("loading",now,.15)
            elif action.kind in ("choose","switch"):
                self.change("menu",now,1.05)
            return action
        if self.phase in ("playing","loading"):
            hit=self.reader.feed(image,now)
            if self.reader.last==now:
                if self.phase=="loading":
                    self.started=now
                    self.rescans=0
                    self.change("playing",now)
                if hit:
                    return Action("beat",self.reader.beat_clock.reason,self.reader.last_point)
                if elapsed>360:
                    return Action("stop","单曲等待超时")
                return WAIT
            if self.phase=="loading":
                return self._loading_step(image,now)
            if now-self.reader.last>1.2:
                self.change("settle",now)
            return WAIT
        # 禁止在暂停、未知对话页、活动以外的画面发送通用确认键。
        if self.phase=="settle":
            if read_menu(image):
                self._return_to_menu(now,1.5)
                return WAIT
            if self.reader.feed(image,now) or self.reader.last==now:
                self.change("playing",now)
                return WAIT
            if elapsed>45:
                return Action("stop","结算未确认，请回到选曲页后重新运行")
            if (self.started is not None and now-self.started>20 and self.reader.taps>0
                    and result_button and now-self.last_check>.6 and not self.returned):
                self.last_check=now
                xy=result_button(image)
                if xy:
                    if not self.last_result or any(abs(u-v)>10 for u,v in zip(xy,self.last_result)):
                        self.last_result=xy
                        return WAIT
                    counts=read_counts(image) if read_counts else None
                    if counts is None and read_counts and self.count_retries<1:
                        self.count_retries+=1
                        return WAIT
                    self.record_counts(counts)
                    self.returned=True
                    self._return_to_menu(now,3.2)
                    note=f"优秀 {counts[0]}，失误 {counts[1]}" if counts else "演出完成"
                    if self.plan.selected_chart is not None:
                        return Action("back",note+"，返回选曲页后结束本次演奏",xy)
                    return Action("back",note+"，返回选曲页核对 S+",xy)
                self.last_result=None
            return WAIT
        return Action("stop","状态异常，停止操作")
