"""每次从选曲页重新确定待演奏的曲目和难度。"""
from dataclasses import dataclass, field

from .selection import Menu, ROWS_Y, ROW_X, SWITCH_XY, START_XY

Chart = tuple[int, bool]
SONGS = ("在银河中孤独摇摆", "丽都假日", "希望有羽毛和翅膀", "十万次心跳", "Triple Threat")
TOTAL = len(SONGS) * 2


@dataclass(frozen=True)
class Action:
    kind: str
    label: str
    point: tuple[int, int] | None = None


def title(chart: Chart) -> str:
    row, hard = chart
    return f"《{SONGS[row]}》{'困难' if hard else '简单'}"


def locked_reason(chart: Chart) -> str:
    return f"{title(chart)}尚未解锁（灰锁），请先通关前一首。"


@dataclass
class Plan:
    attempts: dict[Chart, int] = field(default_factory=dict)
    target: Chart | None = None
    pending: Chart | None = None
    confirmed: set[Chart] = field(default_factory=set)
    last_click: tuple | None = None
    repeats: int = 0
    opened: tuple = ()
    remaining: tuple[Chart, ...] = ()
    zero_hits: int = 0
    # 指定关卡与可变的选曲/加载状态分开。None 表示按原规则扫描。
    selected_chart: Chart | None = None

    def __post_init__(self):
        if self.selected_chart is not None:
            row, hard = self.selected_chart
            if type(row) is not int or not 0 <= row < len(SONGS) or type(hard) is not bool:
                raise ValueError("所选曲目或难度无效")

    def step(self, menu: Menu, *, single_finished: bool = False) -> Action:
        if (len(menu.unlocked) != len(SONGS) or len(menu.ranks) != len(SONGS)
                or any(len(pair) != 2 for pair in menu.ranks)
                or not any(menu.unlocked) or False in menu.unlocked[:sum(menu.unlocked)]):
            return Action("stop", "曲目解锁状态不确定，请核对选曲页")
        if self.selected_chart is not None:
            chart = self.selected_chart
            self.opened = menu.unlocked
            if single_finished:
                if self.pending != chart:
                    return Action("stop", "本局选曲信息不完整，已停止")
                self.pending = self.target = self.last_click = None
                self.remaining = ()
                return Action("done", f"{title(chart)} 已返回选曲页，选择模式已自动停止")
            if not menu.unlocked[chart[0]]:
                return Action("stop", locked_reason(chart))
            self.target = chart
            self.remaining = (chart,)
            return self._navigate(menu)

        # 前置关通过后下一行会从灰锁变成两张唱片。只允许从上往下增加，
        # 回退时不丢弃刚确认的成绩，也不能把范围缩小后误报完成。
        if self.opened and sum(menu.unlocked) < sum(self.opened):
            return Action("stop", "已开放曲目重新显示灰锁，请核对选曲页")
        charts = [(i, h) for i, opened in enumerate(menu.unlocked) if opened
                  for h in (False, True)]
        complete = {key for key in charts if menu.ranks[key[0]][key[1]]}
        if self.confirmed - complete:
            return Action("stop", "之前确认的 S+ 标识消失，请检查选曲画面")
        expanded = bool(self.opened) and self.opened != menu.unlocked
        self.opened = menu.unlocked
        self.confirmed = complete
        if self.pending is not None:
            self.pending = self.target = None
        self.remaining = tuple(k for k in charts if k not in complete)
        if not self.remaining:
            if len(complete) != TOTAL:
                return Action("locked", f"S+ {len(complete)}/{TOTAL}，《{SONGS[sum(self.opened)]}》仍显示灰锁")
            self.pending=self.target=self.last_click=None
            return Action("done", f"五首曲目简单、困难均已确认 S+（{TOTAL}/{TOTAL}），音浪已自动停止")
        if self.zero_hits >= 2:
            return Action("stop", "连续两局优秀次数为 0，请检查空格键和前台输入")
        now = menu.selected, menu.hard
        if self.target not in self.remaining:
            # 同一轮优先尝试最下方新开的曲目，先推进解锁。所有剩余项目
            # 都有一次机会后才重打，避免卡在单曲上。
            self.target = min(self.remaining, key=lambda k: (
                self.attempts.get(k, 0),
                expanded and k[0] != sum(self.opened) - 1,
                k[0] != now[0], k[1] != now[1] if k[0] == now[0] else k[1], k))
        return self._navigate(menu)

    def _navigate(self, menu: Menu) -> Action:
        now = menu.selected, menu.hard
        row, hard = self.target
        label = title(self.target)
        if menu.selected != row:
            action = Action("choose", "选择" + label, (ROW_X, ROWS_Y[row]))
        elif menu.hard is None:
            return Action("stop", "当前难度不明确，停止操作")
        elif menu.hard != hard:
            action = Action("switch", "切换到" + label, SWITCH_XY)
        else:
            count = self.attempts.get(now, 0) + 1
            self.attempts[now] = count
            self.pending = now
            self.last_click = None
            if self.selected_chart is not None:
                return Action("start", f"选择模式 · {label}，仅演奏一局", START_XY)
            return Action("start", f"{label} · 第 {count} 次，已解锁项目中还有 {len(self.remaining)} 项未获 S+", START_XY)
        transition = (now, action.kind, action.point)
        self.repeats = self.repeats + 1 if transition == self.last_click else 1
        self.last_click = transition
        if self.repeats > 2:
            return Action("stop", "选曲或难度连续两次未切换，请检查游戏输入")
        return action
