"""一条龙应用设置入口。载入插件时不创建 Qt 控件。"""
from one_dragon_qt.services.app_setting.app_setting_provider import AppSettingProvider, SettingType

from .const import APP_ID


class RhythmSettings(AppSettingProvider):
    app_id = APP_ID
    setting_type = SettingType.FLYOUT

    @staticmethod
    def get_setting_cls():
        from .settings_view import RhythmFlyout
        return RhythmFlyout
