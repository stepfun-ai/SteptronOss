import asyncio
import multiprocessing as mp
import threading
import time
from queue import Queue

import pytest

import steptronoss.generation.async_generation as async_generation
from steptronoss.exp.rl import EnvTrajectory, StopType
from steptronoss.generation.async_generation import GenerationController
from steptronoss.generation.base_generatable import GenableItem, TrainableItem

pytestmark = pytest.mark.cpu


class FakeTrainable(TrainableItem):
    async def generate(self):
        await asyncio.sleep(0)
        return {"ok": True}

    async def generate_for_train(self):
        await asyncio.sleep(0)
        return [
            EnvTrajectory(
                trajectory=[1, 2, 3],
                is_gen_mask=[0, 1, 1],
                raw_reward=1.0,
                stop_type=StopType.STOP_TOKEN,
            )
        ]


class FakeGeneratable(GenableItem):
    async def generate(self):
        await asyncio.sleep(0)
        return {"ok": True}


class BlockingGenable(GenableItem):
    def __init__(self, state, lock, release_event):
        super().__init__()
        self.state = state
        self.lock = lock
        self.release_event = release_event

    async def generate(self):
        with self.lock:
            active = self.state["active"] + 1
            self.state["active"] = active
            self.state["entered"] += 1
            self.state["max_active"] = max(self.state["max_active"], active)

        try:
            while not self.release_event.is_set():
                await asyncio.sleep(0.01)
            return {"ok": True}
        finally:
            with self.lock:
                self.state["active"] -= 1


class _FakeTqdm:
    def __init__(self, *, total=None, desc="", initial=0, disable=False):
        self.total = total
        self.desc = desc
        self.n = initial
        self.disable = disable
        self.closed = False

    def update(self, n=1):
        self.n += n

    def close(self):
        self.closed = True


def test_generation_controller_with_fake_trainable():
    controller = GenerationController(num_workers=1)
    try:
        result_queue: Queue = Queue()
        controller.submit_with_callback(
            FakeTrainable(),
            for_train=True,
            callback=lambda item, result, q=result_queue: q.put((item, result)),
        )

        item, result = result_queue.get(timeout=5)
        assert isinstance(item, FakeTrainable)
        assert isinstance(result, list)
        assert len(result) == 1
        traj = result[0]
        assert isinstance(traj, EnvTrajectory)
        assert traj.can_be_trained is True
        assert traj.raw_reward == 1.0
        assert traj.trajectory == [1, 2, 3]
        assert traj.is_gen_mask == [0, 1, 1]
    finally:
        controller.shutdown()


def test_generation_controller_set_tqdm(monkeypatch):
    progress_bars = []

    def _fake_tqdm(*args, **kwargs):
        bar = _FakeTqdm(**kwargs)
        progress_bars.append(bar)
        return bar

    monkeypatch.setattr(async_generation, "tqdm", _fake_tqdm)

    controller = GenerationController(num_workers=1)
    try:
        controller.set_tqdm(disabled=False, total=1, desc="Friendly Progress")
        result_queue: Queue = Queue()
        controller.submit_with_callback(
            FakeGeneratable(),
            callback=lambda item, result, q=result_queue: q.put((item, result)),
        )

        item, result = result_queue.get(timeout=5)
        assert isinstance(item, FakeGeneratable)
        assert result == {"ok": True}

        deadline = time.time() + 5
        while time.time() < deadline and (not progress_bars or progress_bars[0].n < 1):
            time.sleep(0.05)

        assert len(progress_bars) == 1
        assert progress_bars[0].desc == "Friendly Progress"
        assert progress_bars[0].total == 1
        assert progress_bars[0].n == 1
        assert progress_bars[0].disable is False
    finally:
        controller.shutdown()

    assert progress_bars[0].closed is True


def test_generation_controller_with_fake_generatable():
    controller = GenerationController(num_workers=1)
    try:
        result_queue: Queue = Queue()
        controller.submit_with_callback(
            FakeGeneratable(),
            callback=lambda item, result, q=result_queue: q.put((item, result)),
        )

        item, result = result_queue.get(timeout=5)
        assert isinstance(item, FakeGeneratable)
        assert result == {"ok": True}
    finally:
        controller.shutdown()


def test_generation_controller_max_concurrent_genables_limits_global_inflight():
    manager = mp.Manager()
    state = manager.dict(active=0, entered=0, max_active=0)
    lock = manager.Lock()
    release_event = manager.Event()

    controller = GenerationController(num_workers=2, max_concurrent_genables=1)
    try:
        result_queue: Queue = Queue()
        for _ in range(2):
            controller.submit_with_callback(
                BlockingGenable(state=state, lock=lock, release_event=release_event),
                callback=lambda item, result, q=result_queue: q.put((item, result)),
            )

        deadline = time.time() + 5
        while time.time() < deadline and state["entered"] < 1:
            time.sleep(0.05)

        assert state["entered"] == 1

        time.sleep(0.3)
        assert state["entered"] == 1
        assert state["max_active"] == 1

        release_event.set()

        first_item, first_result = result_queue.get(timeout=5)
        second_item, second_result = result_queue.get(timeout=5)
        assert isinstance(first_item, BlockingGenable)
        assert isinstance(second_item, BlockingGenable)
        assert first_result == {"ok": True}
        assert second_result == {"ok": True}
        assert state["entered"] == 2
        assert state["max_active"] == 1
    finally:
        controller.shutdown()
        manager.shutdown()


class WaitingGenable(GenableItem):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.finished = threading.Event()

    async def generate(self):
        self.release = asyncio.Event()
        self.loop = asyncio.get_running_loop()
        self.started.set()
        try:
            await self.release.wait()
        finally:
            self.finished.set()


def test_single_worker_accepts_arrivals_while_another_rollout_is_waiting():
    worker = async_generation.SingleGenerationController()
    first = WaitingGenable()
    quick = Queue()
    try:
        worker.submit_with_callback(first, callback=lambda *_: None)
        assert first.started.wait(5)
        worker.submit_with_callback(FakeGeneratable(), callback=lambda _, result: quick.put(result))
        assert quick.get(timeout=2) == {"ok": True}
        assert not first.finished.is_set()
    finally:
        if first.started.is_set() and not first.finished.is_set():
            first.loop.call_soon_threadsafe(first.release.set)
        worker.shutdown()


def test_single_worker_shutdown_cancels_waiting_rollout():
    worker = async_generation.SingleGenerationController()
    first = WaitingGenable()
    outcome = Queue()

    def read_batch():
        try:
            outcome.put(list(worker.generate([first])))
        except RuntimeError as error:
            outcome.put(error)

    reader = threading.Thread(target=read_batch, daemon=True)
    reader.start()
    assert first.started.wait(5)
    stopper = threading.Thread(target=worker.shutdown, daemon=True)
    stopper.start()
    try:
        stopper.join(timeout=2)
        assert not stopper.is_alive()
        assert first.finished.is_set()
        reader.join(timeout=2)
        assert not reader.is_alive()
        assert isinstance(outcome.get_nowait(), RuntimeError)
        with pytest.raises(RuntimeError, match="shut down"):
            worker.submit_with_callback(FakeGeneratable())
    finally:
        if stopper.is_alive():
            first.loop.call_soon_threadsafe(first.release.set)
            stopper.join(timeout=5)


def test_single_worker_batch_api_after_callback():
    worker = async_generation.SingleGenerationController()
    try:
        replies = Queue()
        worker.submit_with_callback(
            FakeGeneratable(),
            task_meta={"prompt": 42},
            callback=lambda item, result: replies.put((item.meta, result)),
        )
        assert replies.get(timeout=5) == ({"prompt": 42}, {"ok": True})
        good, bad = FakeTrainable(), FakeGeneratable()
        results = dict(worker.generate([good, bad], for_train=True))
        assert results[good][0].can_be_trained
        assert isinstance(results[bad], RuntimeError)
    finally:
        worker.shutdown()
    worker.shutdown()


def test_single_worker_reports_cancelled_item_and_keeps_serving():
    class Cancelled(GenableItem):
        async def generate(self):
            raise asyncio.CancelledError

    replies = Queue()
    worker = async_generation.SingleGenerationController()
    try:
        worker.submit_with_callback(Cancelled(), callback=lambda _, result: replies.put(result))
        assert isinstance(replies.get(timeout=2), RuntimeError)
        worker.submit_with_callback(FakeGeneratable(), callback=lambda _, result: replies.put(result))
        assert replies.get(timeout=2) == {"ok": True}
    finally:
        worker.shutdown()


class HeldRequest(GenableItem):
    def __init__(self, started, release):
        super().__init__()
        self.started = started
        self.release = release

    async def generate(self):
        self.started.set()
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        return "slow"


def _start_batch(controller, items):
    replies = Queue()

    def collect():
        try:
            replies.put([value for _, value in controller.generate(items)])
        except RuntimeError as error:
            replies.put(error)

    threading.Thread(target=collect, daemon=True).start()
    return replies


def test_overlapping_batches_keep_their_own_callbacks():
    with mp.Manager() as manager:
        started, release = manager.Event(), manager.Event()
        controller = GenerationController(num_workers=1, max_concurrent_genables=2)
        try:
            first = _start_batch(controller, [HeldRequest(started, release)])
            assert started.wait(15)
            second = _start_batch(controller, [FakeGeneratable()])
            assert second.get(timeout=5) == [{"ok": True}]
            release.set()
            assert first.get(timeout=5) == ["slow"]
        finally:
            release.set()
            controller.shutdown()


def test_parent_shutdown_wakes_batch_reader_and_callback_thread():
    with mp.Manager() as manager:
        started, release = manager.Event(), manager.Event()
        controller = GenerationController(num_workers=1, max_concurrent_genables=1)
        try:
            pending = _start_batch(controller, [HeldRequest(started, release), FakeGeneratable()])
            assert started.wait(15)
            controller.shutdown()
            assert isinstance(pending.get(timeout=2), RuntimeError)
            assert not controller.callback_thread.is_alive()
            for queue in (controller.input_queue, controller.result_queue):
                with pytest.raises(ValueError, match="closed"):
                    queue.get_nowait()
            assert not controller.callback_map
            assert not controller._pending_submissions
            assert not controller._inflight_task_ids
            with pytest.raises(RuntimeError, match="shut down"):
                controller.submit_with_callback(FakeGeneratable())
        finally:
            release.set()
            controller.shutdown()


def test_task_id_can_only_be_reused_after_its_callback_is_dispatched():
    with mp.Manager() as manager:
        started, release = manager.Event(), manager.Event()
        controller = GenerationController(num_workers=1, max_concurrent_genables=1)
        replies = Queue()

        def collect(_item, value):
            replies.put(value)

        try:
            controller.submit_with_callback(HeldRequest(started, release), callback=collect, task_id="job")
            assert started.wait(15)
            with pytest.raises(ValueError, match="job"):
                controller.submit_with_callback(FakeGeneratable(), callback=collect, task_id="job")
            release.set()
            assert replies.get(timeout=5) == "slow"
            controller.submit_with_callback(FakeGeneratable(), callback=collect, task_id="job")
            assert replies.get(timeout=5) == {"ok": True}
        finally:
            release.set()
            controller.shutdown()
