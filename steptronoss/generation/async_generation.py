import asyncio
import multiprocessing as mp
import threading
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from queue import Queue
from typing import Any, NoReturn
from uuid import uuid4

from loguru import logger
from tqdm import tqdm

from steptronoss.exp.rl import EnvTrajectory
from steptronoss.generation.base_generatable import GenableItem, TrainableItem


def _generate_batch(gen_items, for_train, submit, lock, readers):
    """Keep each caller's result stream separate and wake it on shutdown."""
    out_queue = Queue()
    with lock:
        readers.add(out_queue)
    try:
        # Use the controller's unique IDs. Batch-local indices collide when
        # a second caller starts before the first batch has finished.
        for item in gen_items:
            submit(item, for_train, lambda a, b: out_queue.put((a, b)))
        for _ in gen_items:
            output = out_queue.get()
            if output is None:
                raise RuntimeError("Generation worker shut down before the batch completed")
            yield output
    finally:
        with lock:
            readers.discard(out_queue)


class SingleGenerationController:
    def __init__(self):
        self._lock = threading.Lock()
        self._closed = False
        self._readers: set[Queue] = set()
        ready = Future()
        self._worker = threading.Thread(target=self._run, args=(ready,), daemon=True)
        self._worker.start()
        self._loop, self._inbox = ready.result()

    def _run(self, ready: Future):
        try:
            # asyncio.run cancels and drains outstanding generations on shutdown.
            asyncio.run(self._generate_loop(ready))
        except BaseException as exc:
            if ready.done():
                raise
            ready.set_exception(exc)
        finally:
            # Cancelled tasks will never deliver a callback to generate().
            with self._lock:
                self._closed = True
                for reader in self._readers:
                    reader.put(None)

    async def work_on_item(self, item: GenableItem, callback, for_train) -> None:
        try:
            if for_train:
                if not isinstance(item, TrainableItem):
                    raise TypeError(f"Expected TrainableItem for training generation, got {type(item).__name__}")
                result = await item.generate_for_train()
            else:
                result = await item.generate()
        except asyncio.CancelledError:
            if self._closed:
                raise
            # A request cancelled independently must release its parent slot.
            result = RuntimeError("Generation cancelled")
        except Exception as e:
            import traceback

            logger.error("\n".join(traceback.format_exception(e)))
            # Plain RuntimeError is safer to pass between worker processes than
            # arbitrary exception subclasses with custom state.
            result = RuntimeError(f"{type(e).__name__}: {e}")

        callback(item, result)

    def generate(
        self, gen_items: list[GenableItem], for_train: bool = False
    ) -> Iterable[tuple[GenableItem, list[EnvTrajectory] | Any]]:
        yield from _generate_batch(gen_items, for_train, self.submit_with_callback, self._lock, self._readers)

    def submit_with_callback(
        self,
        genable: GenableItem,
        for_train=False,
        callback: Callable[[tuple[GenableItem, Any]], NoReturn] | None = None,
        task_meta: dict | None = None,
    ) -> NoReturn:
        if callback is None:
            callback = print
        with self._lock:
            if self._closed:
                raise RuntimeError("Generation worker has shut down")
            if task_meta:
                genable.meta.update(task_meta)
            self._loop.call_soon_threadsafe(self._inbox.put_nowait, (genable, callback, for_train))

    async def _generate_loop(self, ready: Future):
        inbox = asyncio.Queue()
        ready.set_result((asyncio.get_running_loop(), inbox))
        # Admission is controlled by the parent. Keep accepting submitted
        # work even if every previous generation is waiting on a response.
        tasks = set()

        def completed(task: asyncio.Task):
            tasks.discard(task)
            if not task.cancelled() and (error := task.exception()) is not None:
                logger.opt(exception=error).error("Generation callback failed")

        while (item := await inbox.get()) is not None:
            task = asyncio.create_task(self.work_on_item(*item))
            tasks.add(task)
            task.add_done_callback(completed)

    def shutdown(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._loop.call_soon_threadsafe(self._inbox.put_nowait, None)
        if threading.current_thread() is not self._worker:
            self._worker.join()


def _generation_worker_process(input_queue: mp.Queue, result_queue: mp.Queue) -> None:
    """Worker process entrypoint; uses only picklable args for spawn."""
    worker = SingleGenerationController()
    while True:
        try:
            task = input_queue.get()
            if task is None:
                worker.shutdown()
                break

            item, task_id, for_train = task
            item.meta["_gc_task_id"] = task_id
            worker.submit_with_callback(
                item,
                for_train=for_train,
                callback=lambda x, r, q=result_queue: q.put((x.meta.pop("_gc_task_id"), x, r)),
            )
        except Exception as e:
            logger.error(f"Worker process error: {e}")


class GenerationController:
    def __init__(
        self,
        num_workers: int | None = None,
        max_concurrent_genables: int | None = None,
    ):
        self.num_workers = num_workers or mp.cpu_count()
        if max_concurrent_genables is not None and max_concurrent_genables < 1:
            raise ValueError("max_concurrent_genables must be >= 1")
        self.max_concurrent_genables = max_concurrent_genables
        self.input_queue = mp.Queue()
        self.result_queue = mp.Queue()
        self.callback_map = {}
        self._pending_submissions: deque[tuple[GenableItem, str, bool]] = deque()
        self._inflight_task_ids: set[str] = set()
        self._state_lock = threading.Lock()
        self._readers: set[Queue] = set()
        self._tqdm_disabled = False
        self._tqdm_total: int | None = None
        self._tqdm_desc = "Cumulative Completed"
        self._tqdm_customized = False
        self._progress_bar = None
        self._completed_count = 0

        self._alive = True

        # 启动工作进程
        self.worker_processes: list[mp.Process] = []
        for _ in range(self.num_workers):
            p = mp.Process(
                target=_generation_worker_process,
                args=(self.input_queue, self.result_queue),
                daemon=True,
            )
            p.start()
            self.worker_processes.append(p)

        # 启动回调处理线程（在主进程的主线程中运行）
        self.callback_thread = threading.Thread(target=self._callback_loop, daemon=True)
        self.callback_thread.start()

    def set_tqdm(self, disabled: bool, total: int, desc: str) -> None:
        if total < 0:
            raise ValueError(f"Expected total >= 0, got {total}")
        with self._state_lock:
            self._tqdm_disabled = disabled
            self._tqdm_total = total
            self._tqdm_desc = desc
            self._tqdm_customized = True
            self._close_progress_bar_locked()

    def _callback_loop(self):
        """在主进程的主线程中运行的回调处理循环"""
        while True:
            message = self.result_queue.get()
            if message is None:
                # The last consumer owns close(), including callback-initiated shutdown.
                self.result_queue.close()
                return
            task_id, item, result = message
            with self._state_lock:
                if not self._alive:
                    continue
                assert task_id in self.callback_map
                callback = self.callback_map.pop(task_id)
                self._inflight_task_ids.discard(task_id)
                self._dispatch_pending_locked()
            callback(item, result)
            with self._state_lock:
                if not self._alive:
                    continue
                pbar = self._get_or_create_progress_bar_locked()
                self._completed_count += 1
                if pbar is not None:
                    pbar.update()

    def _close_progress_bar_locked(self) -> None:
        if self._progress_bar is not None:
            self._progress_bar.close()
            self._progress_bar = None

    def _get_or_create_progress_bar_locked(self):
        if self._tqdm_disabled:
            self._close_progress_bar_locked()
            return None
        if self._progress_bar is None:
            self._progress_bar = tqdm(
                total=self._tqdm_total,
                desc=self._tqdm_desc,
                initial=self._completed_count,
                disable=self._tqdm_disabled,
            )
        return self._progress_bar

    def _can_dispatch_locked(self) -> bool:
        return self.max_concurrent_genables is None or len(self._inflight_task_ids) < self.max_concurrent_genables

    def _dispatch_pending_locked(self) -> None:
        # Limit how many genables are handed to worker processes at once. This
        # enforces a controller-wide in-flight cap even though each worker keeps
        # its own local asyncio queue.
        while self._pending_submissions and self._can_dispatch_locked():
            genable, task_id, for_train = self._pending_submissions.popleft()
            self._inflight_task_ids.add(task_id)
            self.input_queue.put((genable, task_id, for_train))

    def generate(
        self, gen_items: list[GenableItem], for_train: bool = False
    ) -> Iterable[tuple[GenableItem, list[EnvTrajectory] | Any]]:
        yield from _generate_batch(gen_items, for_train, self.submit_with_callback, self._state_lock, self._readers)

    def submit_with_callback(
        self,
        genable: GenableItem,
        for_train: bool = False,
        callback: Callable[[tuple[GenableItem, Any]], NoReturn] | None = None,
        task_id: str | None = None,
    ) -> NoReturn:
        """提交单个任务（支持自定义回调）"""
        if callback is None:
            callback = print

        # 生成唯一任务ID
        if task_id is None:
            task_id = str(uuid4())

        with self._state_lock:
            if not self._alive:
                raise RuntimeError("Generation controller has shut down")
            if task_id in self.callback_map:
                raise ValueError(f"Generation task ID {task_id!r} is already in use")
            # 保存回调函数（将在主线程执行）
            self.callback_map[task_id] = callback
            self._pending_submissions.append((genable, task_id, for_train))
            self._dispatch_pending_locked()

    def shutdown(self):
        """关闭控制器"""
        with self._state_lock:
            if not self._alive:
                return
            self._alive = False
            for reader in self._readers:
                reader.put(None)
            self._pending_submissions.clear()
            self._inflight_task_ids.clear()
            self.callback_map.clear()
            self._close_progress_bar_locked()

        # 发送退出信号给工作进程
        for _ in self.worker_processes:
            self.input_queue.put(None)
        self.input_queue.close()

        # 等待工作进程结束
        for p in self.worker_processes:
            p.join(timeout=1)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1)

        # Drain worker replies during shutdown, then release the blocked reader.
        if self.callback_thread.is_alive():
            self.result_queue.put(None)
            if threading.current_thread() is not self.callback_thread:
                self.callback_thread.join(timeout=0.5)
        else:
            self.result_queue.close()
