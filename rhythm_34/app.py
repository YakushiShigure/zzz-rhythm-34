"""一条龙应用入口。只使用宿主提供的截图、前台键鼠及本地 OCR。"""
import time

from one_dragon.base.geometry.point import Point
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.utils.log_utils import log
from zzz_od.application.zzz_application import ZApplication

from . import const
from .session import Session
from .vision import result_exit, result_counts
from .plan import SONGS, TOTAL, title
from .selection import read_menu
from .key import SpaceKey
from .preferences import selected_for_run


def result_point(items):
    """只接受带有演出结算依据的选曲按钮，无确认依据则留给玩家。"""
    labels = {"".join(k.split()).lower(): v.max for k,v in items.items() if v.max}
    if any(x in "".join(labels) for x in ("暂停","是否","购买","消耗","放弃","兑换")):
        return None
    if not ("优秀" in labels and "失误" in labels and "重新开始" in labels):
        return None
    candidates = ("返回选曲","返回选歌","重新选曲","重新选歌","选择歌曲","选择曲目",
                  "返回歌曲列表","返回选曲界面","返回活动","返回","退出","结束演出","完成")
    for name in candidates:
        if name in labels:
            p=labels[name].center
            if 100<=p.x<=1840 and 550<=p.y<=1060:
                return (p.x,p.y)
    return None


class RhythmApp(ZApplication):
    def __init__(self, ctx, config=None):
        super().__init__(ctx=ctx,app_id=const.APP_ID,op_name=const.APP_NAME,
                         need_check_game_win=False,timeout_seconds=5850)
        self.play_config=config
        self.config_error=None
        self.session=None
        self.space = SpaceKey()
        self.paused=False
        self.previous=None
        self.report=None

    def handle_init(self):
        self.space.release()
        super().handle_init()
        # 在启动时固定本次选择。运行中切换设置只影响下次启动。
        self.config_error=None
        try:
            chart=selected_for_run(self.play_config)
        except ValueError as exc:
            self.config_error=str(exc)
            chart=None
        self.session=Session(time.perf_counter(), selected_chart=chart)
        if not self.config_error:
            log.info("[满格音浪] %s", "A 扫描模式" if chart is None
                     else f"B 选择模式 · {title(chart)}，已有 S+ 也会演奏一局")
        self.paused=False
        self.previous=None
        self.report=None

    def handle_pause(self):
        self.paused=True
        self.space.release()
        super().handle_pause()

    def handle_resume(self):
        self.space.release()
        super().handle_resume()
        self.session.resume(time.perf_counter())
        self.paused=False

    def _result(self,rgb):
        xy=result_exit(rgb)
        if xy:
            return xy
        return result_point(self.ctx.ocr_service.get_ocr_result_map(image=rgb,threshold=.68))

    def _counts(self, rgb):
        try:
            counts=result_counts(rgb, self.ctx.ocr, retry=True)
            if counts is None:
                log.info("[满格音浪] 统计数字未确认，不作为 0 次处理")
            return counts
        except Exception:
            log.warning("[满格音浪] 无法读取统计数字，返回选曲页核对 S+")
            return None

    @operation_node(name="检查选曲和演奏画面",is_start_node=True,mute=True,
                    screenshot_before_round=False,node_max_retry_times=0)
    def play(self):
        try:
            return self._step()
        except Exception:
            self.space.release()
            log.exception("满格音浪执行异常")
            return self.round_fail("音游停止，请检查一条龙日志")

    def _refuse(self, reason):
        """由宿主在主线程显示本地警告。无界面的宿主仍可从日志查看原因。"""
        self.space.release()
        log.warning("[满格音浪] 无法开始 · %s", reason)
        try:
            from one_dragon.base.operation.context_notify_event import ContextNotifyEvent
            event = ContextNotifyEvent.warning(f"{const.APP_NAME} · 无法开始", reason)
            self.ctx.dispatch_event(event.EVENT_ID, event)
        except Exception:
            log.debug("[满格音浪] 宿主未显示本地通知", exc_info=True)
        return self.round_fail(reason)

    def _step(self):
        if self.config_error:
            return self._refuse(self.config_error)
        if self.session is not None and self.session.completed is not None:
            self.space.release()
            return self.round_success(self.session.completed.label)
        c=self.ctx.controller
        if not c.is_game_window_ready:
            self.space.release()
            return self.round_fail("请手动打开绝区零，进入活动选曲页")
        if self.previous is None:
            if c.background_mode:
                return self.round_fail("请在一条龙前台模式下运行音游")
            self.previous=c.btn_controller
            c.enable_keyboard()
            c.active_window()
            self.activated=False
            return self.round_wait(wait=.40)
        if self.paused or not self.ctx.run_context.is_context_running:
            self.space.release()
            return self.round_wait(wait=.1)
        if not c.game_win.is_win_active:
            self.space.release()
            if not self.activated and time.perf_counter()-self.session.entered<9:
                return self.round_wait(wait=.15)
            return self.round_fail("游戏已失去焦点，停止音游")
        self.activated=True
        try:
            t=time.perf_counter()
            _,frame=c.screenshot()
            now=time.perf_counter()
            previous_phase=self.session.phase
            a=self.session.step(frame,now,self._result,self._counts,capture_seconds=now-t)
            reader = self.session.reader
            if self.space.down:
                if (self.session.phase != "playing" or self.session.bad_since is not None
                        or not c.game_win.is_win_active or a.kind in ("stop","done")):
                    self.space.release()
                    reader.cancel_press()
                elif reader.release_now(now) or a.kind == "beat":
                    self.space.release()
                    if reader.pressed_at is not None:
                        log.info("[满格音浪] 长按 %d 毫秒，%s，末盘进度 %.0f%%",
                                 round(1000*(now-reader.pressed_at)),reader.rings.reason or "中断",
                                 100*reader.rings.tracks[6].peak if reader.rings.tracks[6].last >= reader.pressed_at-.16 else 0)
                    reader.cancel_press()
            elif reader.pressed_at is not None:
                reader.cancel_press()
            if self.session.bad_since is not None and a.kind=="wait":
                return self.round_wait(wait=.02)
            plan=self.session.plan
            if previous_phase=="loading" and self.session.phase=="playing":
                log.info("[满格音浪] %s 已进入演奏", title(plan.pending))
                self.next_progress = now + 15
            if self.session.phase == "playing" and now >= getattr(self, "next_progress", float("inf")):
                r = self.session.reader
                log.info("[满格音浪] %s 已演奏 %d 秒，按键 %d 次，1 至 6 号盘提示 %s，最长间隔 %d 毫秒",
                         title(plan.pending), round(now-self.session.started), r.sent,
                         "/".join(map(str,r.slot_counts)), round(1000*r.max_gap))
                if r.rings is not None:
                    log.info("[满格音浪] 蓝环提示 %d 次，末盘蓝环 %d 次，长按 %d 次，末盘确认松开 %d 次",
                             r.rings.preview,r.rings.endpoints,r.rings.holds,r.rings.finished)
                self.next_progress = now + 15
            if a.kind=="rescan":
                log.info("[满格音浪] %s",a.label)
            report = (plan.opened, plan.remaining)
            if plan.selected_chart is None and plan.opened and self.report != report:
                if self.report:
                    for i, opened in enumerate(plan.opened):
                        if opened and not self.report[0][i]:
                            log.info("[满格音浪] 《%s》已解锁，已复核简单和困难评级", SONGS[i])
                self.report=report
                locked = "、".join(SONGS[i] for i, flag in enumerate(plan.opened) if not flag)
                log.info("[满格音浪] S+ %d/%d，待演奏 %s，未解锁 %s", len(plan.confirmed),
                         TOTAL, "、".join(map(title,plan.remaining)) or "无", locked or "无")
            if a.kind=="stop":
                if plan.selected_chart is not None and self.session.phase == "menu":
                    return self._refuse(a.label)
                return self.round_fail(a.label)
            if a.kind=="done":
                self.space.release()
                log.info("[满格音浪] %s",a.label)
                return self.round_success(a.label)
            if a.point is not None:
                if a.kind=="beat":
                    clock=reader.beat_clock
                    if clock.due is not None and clock.reason=="预测":
                        wait=clock.due-time.perf_counter()
                        if wait>0:
                            time.sleep(min(wait,self.session.reader.horizon+.002))
                        if time.perf_counter()-clock.due>.145:
                            self.session.reader.late+=1
                            return self.round_wait(wait=.005)
                else:
                    log.info("[满格音浪] %s",a.label)
                    if a.kind=="start":
                        log.info("[满格音浪] 本局提前量 %d 毫秒", self.session.active_lead)
                    if a.kind=="back" and plan.pending:
                        r=self.session.reader
                        log.info("[满格音浪] %s 按键 %d 次，恢复 %d 组，过晚跳过 %d 次，"
                                 "丢弃失效画面 %d 帧，最长采样间隔 %d 毫秒，过滤六号盘闪光 %d 次",
                                 title(plan.pending),r.sent,r.clock.rescued,r.late,
                                 self.session.bad_frames,round(1000*r.max_gap),r.ignored_flashes)
                        log.info("[满格音浪] 1 至 6 号盘有效提示 %s，按三盘规律处理 %d 组，识别模式切换 %d 次",
                                 "/".join(map(str, r.slot_counts)), r.pair_taps, r.mode_changes)
                        if r.rings is not None:
                            log.info("[满格音浪] 点按 %d 次，长按 %d 次，末盘进度确认 %d 次，按前盘时长松开 %d 次",
                                     r.sent-r.rings.holds, r.rings.holds, r.rings.finished, r.rings.estimated)
                            log.info("[满格音浪] 最慢截图 %.1f 毫秒，超过 120/250/450 毫秒 %s 帧，"
                                     "演奏界面未识别 %d 帧，补读金色光柱 %d 次，尾段恢复 %d 次",
                                     r.max_capture*1000, "/".join(map(str,r.stalls)),
                                     r.drop_hud, r.extra_beams, r.clock.tail_hits)
                            log.info("[满格音浪] 亮鼓续读 %d 帧，首盘迟到修正 %d 次，按键后未识别 %d 帧，"
                                     "未识别原因 %s",r.glow_frames,r.clock.corrected_starts,r.after_hit_loss,
                                     "、".join(f"{k} {v}" for k,v in r.rejects.items() if v) or "无")
                            log.info("[满格音浪] 三盘复核 %d 次，提前六盘排除 %d 次，稀疏盘校时 %d 次，"
                                     "双盘同亮 %d 次，分组 %d 次，换组时未能预测 %d 组 %s",
                                     r.clock.middle_repairs,r.clock.premature_six,r.clock.sparse_repairs,
                                     r.simultaneous,r.clock.split_starts,r.incomplete,
                                     "、".join(f"{k}×{n}" for k,n in r.incomplete_shapes.most_common(5)) or "")
                            if r.clock.robust:
                                log.info("[满格音浪] 保留五盘预测 %d 次，多盘复核发键 %d 次，前盘复核发键 %d 次",
                                         r.clock.six_guarded,r.clock.consensus_hits,r.clock.short_hits)
                                if r.clock.even_tail or r.clock.fast_tail:
                                    log.info("[满格音浪] 偶数盘复核通过 %d 次，末三盘补按 %d 次",
                                             r.clock.even_confirmed,r.clock.final_three_hits)
                                    log.info("[满格音浪] 遮挡暂存 %d 盘，复核恢复 %d 盘，断读清组 %d 次，局部变速 %d 次",
                                             r.shadow_seen,r.shadow_used,r.shadow_resets,r.clock.local_hits)
                                    if r.clock.fast_tail:
                                        log.info("[满格音浪] 首尾复核触发 %d 次，暂存处理 %s",
                                                 r.clock.span_hits,"、".join(f"{k} {v}" for k,v in r.shadow_stats.items()) or "无")
                                    for diag in r.issues+r.clock.rejections:
                                        log.info("[满格音浪] 局部复核 %s",diag)
                if self.paused or not self.ctx.run_context.is_context_running or not c.game_win.is_win_active:
                    return self.round_fail("前台状态变化，停止操作")
                if a.kind=="beat":
                    def allowed():
                        return (not self.paused and self.ctx.run_context.is_context_running
                                and c.is_game_window_ready and c.game_win.is_win_active
                                and self.session.reader is reader)
                    # 混合关点按期间继续采集新一组提示。定时器只负责松开，
                    # 按下仍由主循环在复核前台状态后发出。
                    limit=3.5 if reader.want_hold else (.038 if reader.rings is not None else None)
                    if not self.space.press(c, allowed, limit=limit):
                        self.space.release()
                        return self.round_fail("前台或按键状态变化，停止操作")
                    reader.sent+=1
                    if reader.want_hold:
                        reader.start_press(time.perf_counter())
                    elif reader.rings is None:
                        try:
                            time.sleep(.038)
                        finally:
                            self.space.release()
                    if reader.rings is not None:
                        kind="长按" if reader.want_hold else "点按"
                        log.info("[满格音浪] 第 %d 次 %s→%s，%s，依据盘 %s，交叠 %d，冲突 %d",
                                 reader.sent,reader.last_kind or "开局",kind,clock.reason,
                                 reader.sources,reader.overlaps,reader.conflicts)
                        if (reader.clock.fast_tail and not reader.want_hold
                                and clock.reason=="预测" and clock.fit_kind=="首尾复核"):
                            log.info("[满格音浪] 第 %d 次按键经首尾盘与局内速度复核",reader.sent)
                        reader.last_kind=kind
                else:
                    point=Point(*a.point)
                    is_start=a.kind in ("start","retry_start")
                    if is_start:
                        # 先移动鼠标，等待悬停状态刷新，再复核，避免在转场时误点。
                        c.mouse_move(point)
                        begin=time.perf_counter()
                        _,latest=c.screenshot()
                        if time.perf_counter()-begin>.45 or read_menu(latest)!=self.session.launch_menu:
                            log.info("[满格音浪] 开始前画面有变化，本次不点击，等待复核")
                            return self.round_wait(wait=.08)
                        if self.paused or not self.ctx.run_context.is_context_running or not c.game_win.is_win_active:
                            return self.round_fail("游戏已失去焦点，取消开始")
                    if not c.click(point,press_time=.135 if is_start else .09):
                        return self.round_fail("一条龙点击失败")
            return self.round_wait(wait_round_time=self.session.interval)
        finally:
            if self.paused or not self.ctx.run_context.is_context_running:
                self.space.release()

    def after_operation_done(self,result):
        self.paused=True
        self.space.release()
        if self.previous is not None:
            self.ctx.controller.btn_controller=self.previous
            self.previous=None
        super().after_operation_done(result)
