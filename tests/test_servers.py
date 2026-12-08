import threading
import time

from tgsearch.servers import ModelService, spawn


def test_child_outlives_the_thread_that_asked_for_it():
    children = []
    asker = threading.Thread(target=lambda: children.append(spawn(["sleep", "30"])))
    asker.start()
    asker.join()
    time.sleep(0.3)
    try:
        assert children[0].poll() is None
    finally:
        children[0].terminate()
        children[0].wait()


class FakeServer:
    def __init__(self, n: int):
        self.url, self.running = f"http://fake/{n}", True

    def alive(self) -> bool:
        return self.running

    def stop(self) -> None:
        self.running = False


def test_parallel_first_calls_start_one_server_and_a_dead_one_is_replaced():
    made: list[FakeServer] = []

    def factory() -> FakeServer:
        time.sleep(0.05)
        made.append(FakeServer(len(made) + 1))
        return made[-1]

    service = ModelService(factory)
    urls: list[str] = []
    callers = [threading.Thread(target=lambda: urls.append(service.url())) for _ in range(8)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert set(urls) == {"http://fake/1"} and len(made) == 1
    made[0].running = False
    assert service.url() == "http://fake/2"
