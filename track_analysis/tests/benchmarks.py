import random
from typing import Protocol, Dict, Any, List, Callable, Tuple

from track_analysis.components.md_common_python.py_common import logging
from track_analysis.components.md_common_python.py_common.logging import HoornLogger
from track_analysis.components.track_analysis.configuration.version_0 import AppConfig

def sum_for_loop(ls: List[int]):
    sum = 0
    for x in ls:
        sum += x
    return sum

def sum_built_in(ls: List[int]):
    sum(ls)

class RegistryContext(Protocol):
    @property
    def logger(self) -> logging.HoornLogger: ...

    @property
    def configuration(self) -> AppConfig: ...


class Plugin:
    def __init__(self, logger: HoornLogger, app_config: AppConfig):
        self._logger: HoornLogger = logger
        self._app_config: AppConfig = app_config

        random_list_test: List[int] = []
        for i in range(0, 300):
            random_list_test.append(random.randint(1, 100))

        self._random_list = random_list_test

    def test_for_loop_sum(self):
        sum_for_loop(self._random_list)

    def test_built_in_sum(self):
        sum_built_in(self._random_list)

    def provide_benchmark_suites(self) -> List[Tuple[str, List[Callable]]]:


        return [
            ("summation_test", [
                self.test_for_loop_sum,
                self.test_built_in_sum,
            ]),
        ]

    def register(self) -> Dict[str, Any]:
        return {
            "benchmark-provider": self,
        }


def register(registry_context: RegistryContext) -> Dict[str, Any]:
    plugin = Plugin(registry_context.logger, registry_context.configuration)
    return plugin.register()
