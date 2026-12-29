"""独立运行页的齿轮弹窗。仅保存选择，不在界面线程发送游戏输入。"""
from time import sleep
from PySide6.QtCore import QObject, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QRadioButton, QVBoxLayout,
)
from qfluentwidgets import isDarkTheme, themeColor
from one_dragon_qt.widgets.app_setting.app_setting_flyout import AppSettingFlyout

from .const import APP_ID
from .plan import SONGS, title, locked_reason
from .selection import read_menu
from .preferences import SCAN, SELECT, read_choice, save_choice

CENTER = Qt.AlignmentFlag.AlignCenter


class LockPreview(QObject):
    """仅在空闲时独立读取选曲页。预览不激活游戏，不改变设置，也不参与启动判定。"""
    locked = Signal(int, str)

    def __init__(self, ctx, revision, index):
        super().__init__()
        self.ctx, self.revision, self.index = ctx, revision, index

    def check(self):
        try:
            controller = getattr(self.ctx, "controller", None)
            row = self.index // 2
            previous = None
            for n in range(3):
                if n:
                    sleep(.07)
                if not (getattr(self.ctx.run_context, "is_context_stop", False)
                        and controller and controller.is_game_window_ready):
                    return
                menu = read_menu(controller.get_screenshot(independent=True))
                if (menu is None or menu.unlocked[row] or (n and menu != previous)
                        or False in menu.unlocked[:sum(menu.unlocked)]):
                    return
                previous = menu
            self.locked.emit(self.revision, locked_reason((row, bool(self.index % 2))))
        except Exception:
            # 游戏未启动或尚未初始化截图器时，留给前台启动流程核对。
            return


class ChartChoice(QRadioButton):
    """整个单元格均可点击，便于在相邻难度间切换。"""

    def hitButton(self, pos):
        return self.rect().contains(pos)


class RhythmFlyout(AppSettingFlyout):
    def _setup_ui(self, layout: QVBoxLayout):
        self.setFixedWidth(396)
        self.setObjectName("RhythmFlyout")
        self.config = None
        self.mode = SCAN
        self.index = None
        self._style()
        self.revision = 0
        self.check_timer = QTimer(self)
        self.check_timer.setSingleShot(True)
        self.check_timer.timeout.connect(self._preview)

        heading = QHBoxLayout()
        label = QLabel("演奏模式")
        label.setObjectName("heading")
        heading.addWidget(label)
        heading.addStretch()
        self.save_label = QLabel("选择后自动保存")
        self.save_label.setObjectName("muted")
        heading.addWidget(self.save_label)
        layout.addLayout(heading)

        self.modes = QButtonGroup(self)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        for i, text in enumerate(("A   扫描模式", "B   选择模式")):
            button = QPushButton(text)
            button.setObjectName("mode")
            button.setCheckable(True)
            button.setMinimumHeight(34)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.modes.addButton(button, i)
            mode_row.addWidget(button, 1)
        layout.addLayout(mode_row)
        self.hint = QLabel()
        self.hint.setObjectName("hint")
        self.hint.setMinimumHeight(22)
        layout.addWidget(self.hint)

        self.table = QFrame()
        self.table.setObjectName("table")
        grid = QGridLayout(self.table)
        grid.setContentsMargins(10, 4, 8, 6)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(0)
        grid.setColumnStretch(1, 1)
        grid.setColumnMinimumWidth(0, 26)
        for col, text in ((1, "曲目"), (2, "简单"), (3, "困难")):
            header = QLabel(text)
            header.setObjectName("head")
            header.setFixedHeight(28)
            if col > 1:
                header.setAlignment(CENTER)
            grid.addWidget(header, 0, col)
        self.charts = QButtonGroup(self)
        self.names = []
        for row, name in enumerate(SONGS):
            line = QFrame()
            line.setObjectName("line")
            line.setFixedHeight(1)
            y = 2 * row + 1
            grid.addWidget(line, y, 0, 1, 4)
            num = QLabel(f"{row+1:02}")
            num.setObjectName("number")
            grid.addWidget(num, y+1, 0)
            song = QLabel(name)
            song.setObjectName("song")
            grid.addWidget(song, y+1, 1)
            self.names.append(song)
            for h in (0, 1):
                option = ChartChoice()
                option.setObjectName("chart")
                option.setFixedSize(60, 35)
                option.setCursor(Qt.CursorShape.PointingHandCursor)
                option.setAccessibleName(title((row, bool(h))))
                option.setToolTip(option.accessibleName())
                self.charts.addButton(option, 2*row+h)
                grid.addWidget(option, y+1, 2+h, CENTER)
        layout.addWidget(self.table)
        self.footer = QLabel()
        self.footer.setWordWrap(True)
        self.footer.setObjectName("muted")
        self.footer.setMinimumHeight(22)
        layout.addWidget(self.footer)
        self.modes.idClicked.connect(self._change_mode)
        self.charts.idClicked.connect(self._choose_chart)

    def init_config(self):
        self.config = self.ctx.run_context.get_config(
            app_id=APP_ID, instance_idx=self.ctx.current_instance_idx, group_id=self.group_id)
        try:
            self.mode, self.index = read_choice(self.config)
        except ValueError:
            self.mode, self.index = SCAN, None
            self.save_label.setText("请重新选择模式")
        self._render()

    def _render(self):
        manual = self.mode == SELECT
        self.modes.button(int(manual)).setChecked(True)
        self.table.setEnabled(manual)
        self.charts.setExclusive(False)
        for option in self.charts.buttons():
            option.setChecked(self.charts.id(option) == self.index)
        self.charts.setExclusive(True)
        for i, label in enumerate(self.names):
            font = label.font()
            font.setBold(manual and self.index is not None and self.index//2 == i)
            label.setFont(font)
        if manual:
            self.hint.setText("只演奏一局，S+ 也可重玩。灰锁关卡无法开始。")
        else:
            self.hint.setText("自动挑战未获 S+ 的关卡，十项全部达标后停止。")
        key = str(getattr(self.ctx, "key_start_running", "") or "").upper()
        start = f"按 {key} 开始" if key else "点击「开始」"
        self.revision += 1
        self.check_timer.stop()
        self.footer.setStyleSheet("")
        self.footer.setText("请先点选上方曲目对应的难度。"
                            if manual and self.index is None
                            else f"进入活动选曲页，{start}。")

        if manual and self.index is not None:
            self.check_timer.start(100)

    def _preview(self):
        if self.isVisible() and self.mode == SELECT and self.index is not None:
            job = LockPreview(self.ctx, self.revision, self.index)
            job.locked.connect(self._show_lock, Qt.ConnectionType.QueuedConnection)
            QThreadPool.globalInstance().start(job.check)

    @Slot(int, str)
    def _show_lock(self, revision, message):
        if revision == self.revision and self.isVisible():
            color = "#FFC678" if isDarkTheme() else "#984004"
            self.footer.setStyleSheet(f"color:{color};")
            self.footer.setText(message)

    def _change_mode(self, number):
        self.mode = SELECT if number == 1 else SCAN
        self._store()

    def _choose_chart(self, number):
        if self.mode == SELECT:
            self.index = number
            self._store()

    def _store(self):
        try:
            save_choice(self.config, self.mode, self.index)
        except (OSError, ValueError):
            self.save_label.setText("保存失败，请重试")
        else:
            self.save_label.setText("已保存")
        self._render()

    def _style(self):
        dark = isDarkTheme()
        text, muted, border, panel, idle, disabled = (
            ("#F3F5F9", "#ADB8CA", "#434853", "#282E37", "#313844", "#8B95A5")
            if dark else
            ("#1F2631", "#576679", "#D8DEE7", "#FFFFFF", "#EFF2F6", "#778397")
        )
        accent = themeColor()
        if dark and accent.lightness() < 155:
            accent = accent.lighter(155)
        if not dark and accent.lightness() > 132:
            accent = accent.darker(135)
        ink = "#101820" if accent.lightness() > 145 else "white"
        color = accent.name()
        self.setStyleSheet(f"""
            QWidget#RhythmFlyout QLabel {{ color:{text}; font-size:13px; background:transparent; }}
            QWidget#RhythmFlyout QLabel#heading {{ font-size:16px; font-weight:600; }}
            QWidget#RhythmFlyout QLabel#head, QWidget#RhythmFlyout QLabel#number,
            QWidget#RhythmFlyout QLabel#muted {{ color:{muted}; font-size:12px; }}
            QWidget#RhythmFlyout QLabel#song:disabled {{ color:{disabled}; }}
            QPushButton#mode {{ border:1px solid {border}; border-radius:6px; padding:3px 8px;
                                color:{text}; background:{idle}; font-size:14px; }}
            QPushButton#mode:hover {{ border-color:{color}; }}
            QPushButton#mode:checked {{ color:{ink}; background:{color}; border-color:{color}; font-weight:600; }}
            QFrame#table {{ background:{panel}; border:1px solid {border}; border-radius:8px; }}
            QFrame#line {{ border:0; background:{border}; }}
            QRadioButton#chart {{ padding:0px 21px; spacing:0px; border-radius:5px; }}
            QRadioButton#chart:enabled:hover, QRadioButton#chart:focus {{ background:{idle}; }}
            QRadioButton#chart::indicator {{ width:14px; height:14px; border:2px solid {muted};
                                            border-radius:9px; background:{panel}; }}
            QRadioButton#chart::indicator:disabled {{ border-color:{border}; }}
            QRadioButton#chart::indicator:checked {{ border:5px solid {color}; width:8px; height:8px; }}
            QRadioButton#chart::indicator:disabled:checked {{ border:5px solid {disabled}; }}
        """)
