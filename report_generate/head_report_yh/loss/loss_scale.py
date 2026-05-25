import os
import json

from typing import Optional
from swift.loss_scale import (
    LossScale, 
    loss_scale_map
)
from swift.loss_scale.utils import calculate_loss_scale


class CTHeadLossScale(LossScale):
    loss_scale_config = 'ct_head.json'
    default_scale = 1.0
    label_list = []

    def get_default_scale(self):
        return {name: [self.default_scale] for name in self.label_list}

    def __init__(self, base_strategy='default'):
        super().__init__(base_strategy)
        self.loss_scale_map = self.get_default_scale()
        if self.loss_scale_config is not None:
            path = os.path.dirname(os.path.abspath(__file__))
            config_path = os.path.join(path, 'config', self.loss_scale_config)
            with open(config_path, 'r', encoding='utf-8') as json_file:
                self.loss_scale_map.update(json.load(json_file))

    def get_loss_scale(self, context: str, *, query: Optional[str] = None):
        if isinstance(context, str):
            return calculate_loss_scale(query, context, self.loss_scale_map)
        return super().get_loss_scale(context)


loss_scale_map["med-ct_head"] = CTHeadLossScale
