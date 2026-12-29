from one_dragon.base.operation.application.application_config import ApplicationConfig
from one_dragon.base.operation.application.application_factory import ApplicationFactory

from . import const


class RhythmFactory(ApplicationFactory):
    def __init__(self, ctx):
        super().__init__(const)
        self.ctx = ctx

    def create_application(self, instance_idx, group_id):
        from .app import RhythmApp
        return RhythmApp(self.ctx, self.get_config(instance_idx, group_id))

    def create_config(self, instance_idx, group_id):
        return ApplicationConfig(const.APP_ID, instance_idx, group_id)
